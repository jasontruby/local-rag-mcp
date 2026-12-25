"""WebSocket bridge exposing a local desktop Chrome Gemini Nano tab to Tailscale clients."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from fastapi import WebSocket


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def is_loopback_direct(ws: WebSocket) -> bool:
    """Allow worker connections only from direct localhost (reject Tailscale/proxy forwards)."""
    client_host = (ws.client.host if ws.client else "") or ""
    if client_host not in ("127.0.0.1", "::1", "testclient"):
        return False
    # Reject requests forwarded by tailscale serve or any reverse proxy
    for hdr in ("x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "tailscale-user-login", "forwarded"):
        if ws.headers.get(hdr):
            return False
    return True


@dataclass
class WorkerState:
    websocket: WebSocket
    connected_at: str = field(default_factory=_now_iso)
    availability: str = "unknown"
    input_quota: int = 0
    user_agent: str = ""
    requests_served: int = 0
    last_seen: str = field(default_factory=_now_iso)


class NanoBridge:
    """Single-worker async bridge routing /api/nano/chat requests to local Chrome."""

    def __init__(self) -> None:
        self._worker: WorkerState | None = None
        self._pending: dict[str, asyncio.Queue[dict[str, Any]]] = {}
        self._gen_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()

    def status(self) -> dict[str, Any]:
        w = self._worker
        if not w:
            return {
                "connected": False,
                "availability": "no_worker",
                "input_quota": 0,
                "requests_served": 0,
                "busy": False,
                "connected_at": "",
                "last_seen": "",
            }
        return {
            "connected": True,
            "availability": w.availability,
            "input_quota": w.input_quota,
            "requests_served": w.requests_served,
            "busy": self._gen_lock.locked(),
            "connected_at": w.connected_at,
            "last_seen": w.last_seen,
        }

    async def handle_worker_socket(self, ws: WebSocket) -> None:
        """Accept and service a single local Chrome worker WebSocket connection."""
        await ws.accept()
        old = self._worker
        state = WorkerState(
            websocket=ws,
            user_agent=ws.headers.get("user-agent", "")[:160],
        )
        self._worker = state
        # Close any superseded worker cleanly
        if old is not None and old.websocket is not ws:
            try:
                await old.websocket.close(code=1000, reason="Replaced by newer worker tab")
            except Exception:
                pass

        try:
            while True:
                raw = await ws.receive_text()
                state.last_seen = _now_iso()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                mtype = msg.get("type")
                if mtype == "status":
                    state.availability = str(msg.get("availability") or state.availability)
                    if msg.get("input_quota") is not None:
                        try:
                            state.input_quota = int(msg["input_quota"])
                        except (TypeError, ValueError):
                            pass
                elif mtype == "ping":
                    await self._safe_send(ws, {"type": "pong"})
                elif mtype in ("meta", "delta", "done", "error"):
                    req_id = str(msg.get("request_id") or "")
                    q = self._pending.get(req_id)
                    if q is not None:
                        await q.put(msg)
        except Exception:
            pass
        finally:
            if self._worker is state:
                self._worker = None
            # Unblock any waiting request immediately
            for req_id, q in list(self._pending.items()):
                await q.put({"type": "error", "request_id": req_id, "message": "PC Nano worker tab disconnected."})

    async def _safe_send(self, ws: WebSocket, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            await ws.send_text(json.dumps(payload))

    async def send_reset(self) -> bool:
        w = self._worker
        if not w:
            return False
        try:
            await self._safe_send(w.websocket, {"type": "reset"})
            return True
        except Exception:
            return False

    async def stream_generate(
        self,
        *,
        prompt: str,
        system_prompt: str = "",
        timeout_seconds: float = 120.0,
    ) -> AsyncIterator[str]:
        """Stream NDJSON events from the connected local Chrome Nano worker."""
        if self._worker is None:
            yield json.dumps({
                "type": "error",
                "message": "PC Gemini Nano worker tab is not connected. Open http://127.0.0.1:8765/worker in desktop Chrome on the host PC.",
            }) + "\n"
            return

        async with self._gen_lock:
            worker = self._worker
            if worker is None:
                yield json.dumps({"type": "error", "message": "PC Gemini Nano worker disconnected."}) + "\n"
                return
            if worker.availability not in ("available", "downloadable", "unknown"):
                yield json.dumps({
                    "type": "error",
                    "message": f"PC Gemini Nano status is '{worker.availability}'. Open /worker in Chrome to check or download the model.",
                }) + "\n"
                return

            req_id = uuid.uuid4().hex[:12]
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            self._pending[req_id] = queue
            completed = False

            try:
                await self._safe_send(
                    worker.websocket,
                    {
                        "type": "generate",
                        "request_id": req_id,
                        "system_prompt": system_prompt,
                        "prompt": prompt,
                    },
                )
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=timeout_seconds)
                    except asyncio.TimeoutError:
                        yield json.dumps({"type": "error", "message": "Timed out waiting for PC Gemini Nano."}) + "\n"
                        break

                    etype = event.get("type")
                    yield json.dumps(event) + "\n"
                    if etype in ("done", "error"):
                        completed = etype == "done"
                        if completed:
                            worker.requests_served += 1
                        break
            except asyncio.CancelledError:
                if self._worker is worker:
                    try:
                        await self._safe_send(worker.websocket, {"type": "cancel", "request_id": req_id})
                    except Exception:
                        pass
                raise
            except Exception as exc:
                yield json.dumps({"type": "error", "message": f"Bridge send error: {exc}"}) + "\n"
            finally:
                self._pending.pop(req_id, None)
                if not completed and self._worker is worker:
                    try:
                        await self._safe_send(worker.websocket, {"type": "cancel", "request_id": req_id})
                    except Exception:
                        pass
