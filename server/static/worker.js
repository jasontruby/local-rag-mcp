/* Local Chrome Gemini Nano Worker Bridge — runs only on the host PC at http://127.0.0.1:8765/worker */

const workerState = {
  ws: null,
  availability: "checking",
  baseSession: null,
  baseSystemPrompt: "",
  inputQuota: 0,
  served: 0,
  activeAbort: null,
  activeReqId: "",
  reconnectTimer: null,
  pingTimer: null,
  wakeLock: null,
};

function $(id) {
  return document.getElementById(id);
}

function logLine(msg) {
  const ts = new Date().toLocaleTimeString();
  const pre = $("worker-log");
  pre.textContent += `[${ts}] ${msg}\n`;
  if (pre.textContent.length > 24000) {
    pre.textContent = pre.textContent.slice(-18000);
  }
  pre.scrollTop = pre.scrollHeight;
}

function setWsUI(cls, text) {
  $("ws-dot").className = `dot ${cls}`;
  $("ws-label").textContent = text;
}

function setNanoUI(cls, text, showPrepare = false) {
  $("nano-dot").className = `dot ${cls}`;
  $("nano-label").textContent = text;
  $("btn-prepare").classList.toggle("hidden", !showPrepare);
}

function sendJson(obj) {
  if (workerState.ws && workerState.ws.readyState === WebSocket.OPEN) {
    workerState.ws.send(JSON.stringify(obj));
  }
}

function reportStatus() {
  sendJson({
    type: "status",
    availability: workerState.availability,
    input_quota: workerState.inputQuota,
  });
}

async function checkNanoAvailability() {
  if (!("LanguageModel" in self)) {
    workerState.availability = "unavailable";
    setNanoUI("err", "Chrome LanguageModel API not detected. Open this page in desktop Chrome with Prompt API enabled.");
    reportStatus();
    return;
  }
  try {
    const status = await self.LanguageModel.availability();
    workerState.availability = status;
    if (status === "available") {
      setNanoUI("ok", "Gemini Nano: available");
    } else if (status === "downloadable") {
      setNanoUI("warn", "Gemini Nano: downloadable — click Prepare below", true);
    } else if (status === "downloading") {
      setNanoUI("warn", "Gemini Nano: downloading…", false);
    } else {
      setNanoUI("err", `Gemini Nano: ${status}`);
    }
    reportStatus();
  } catch (err) {
    workerState.availability = "unavailable";
    setNanoUI("err", `Availability check error: ${err.message}`);
    reportStatus();
  }
}

function destroyBaseSession() {
  if (workerState.baseSession && typeof workerState.baseSession.destroy === "function") {
    try { workerState.baseSession.destroy(); } catch {}
  }
  workerState.baseSession = null;
  workerState.baseSystemPrompt = "";
}

async function ensureBaseSession(systemPrompt) {
  const sys = systemPrompt || "You are a concise, technically precise assistant answering questions from a local reference library using ONLY the provided Context.";
  if (workerState.baseSession && workerState.baseSystemPrompt === sys) {
    return workerState.baseSession;
  }
  destroyBaseSession();
  if (!("LanguageModel" in self)) {
    throw new Error("Chrome Built-in AI (LanguageModel) is unavailable on this browser.");
  }
  const session = await self.LanguageModel.create({
    initialPrompts: [{ role: "system", content: sys }],
    monitor(m) {
      m.addEventListener("downloadprogress", (e) => {
        const pct = ((e.loaded || 0) * 100).toFixed(1);
        workerState.availability = "downloading";
        setNanoUI("warn", `Downloading Gemini Nano: ${pct}%`, false);
        reportStatus();
      });
    },
  });
  workerState.baseSession = session;
  workerState.baseSystemPrompt = sys;
  workerState.availability = "available";
  workerState.inputQuota = Number(session.inputQuota || 0);
  $("quota-pill").textContent = workerState.inputQuota ? `Quota: ${workerState.inputQuota} tok` : "Quota: unknown";
  setNanoUI("ok", "Gemini Nano: ready");
  reportStatus();
  logLine(`Created base LanguageModel session (quota=${workerState.inputQuota || "unknown"}).`);
  return session;
}

async function getFreshQuerySession(systemPrompt) {
  const base = await ensureBaseSession(systemPrompt);
  if (typeof base.clone === "function") {
    try {
      const cloned = await base.clone();
      return { session: cloned, ephemeral: true };
    } catch {
      // Fallback below if clone is unsupported on this Chrome build
    }
  }
  const fresh = await self.LanguageModel.create({
    initialPrompts: systemPrompt ? [{ role: "system", content: systemPrompt }] : undefined,
  });
  return { session: fresh, ephemeral: true };
}

async function handleGenerate(msg) {
  const reqId = msg.request_id;
  const prompt = String(msg.prompt || "");
  const systemPrompt = String(msg.system_prompt || "");

  if (workerState.activeAbort) {
    workerState.activeAbort.abort();
  }
  const abortCtrl = new AbortController();
  workerState.activeAbort = abortCtrl;
  workerState.activeReqId = reqId;
  $("busy-pill").textContent = `Running ${reqId}`;
  logLine(`Request ${reqId}: prompt chars=${prompt.length}`);

  let querySession = null;
  try {
    const acquired = await getFreshQuerySession(systemPrompt);
    querySession = acquired.session;
    const quota = Number(querySession.inputQuota || workerState.inputQuota || 0);
    let usage = 0;
    if (typeof querySession.measureInputUsage === "function") {
      try {
        usage = Number(await querySession.measureInputUsage(prompt));
      } catch {}
    }
    sendJson({ type: "meta", request_id: reqId, input_usage: usage, input_quota: quota });

    if (quota > 0 && usage > quota - 120) {
      throw new Error(`Prompt (${usage} tok) exceeds safe margin for Nano inputQuota (${quota}). Lower Token Budget or Top K.`);
    }

    let emitted = "";
    const stream = querySession.promptStreaming(prompt, { signal: abortCtrl.signal });
    for await (const chunk of stream) {
      let delta = chunk;
      // Handle both cumulative-string and delta-string Chrome streaming builds
      if (emitted && chunk.startsWith(emitted)) {
        delta = chunk.slice(emitted.length);
        emitted = chunk;
      } else {
        emitted += chunk;
      }
      if (delta) {
        sendJson({ type: "delta", request_id: reqId, text: delta });
      }
    }

    workerState.served += 1;
    $("served-pill").textContent = `Served: ${workerState.served}`;
    sendJson({ type: "done", request_id: reqId });
    logLine(`Request ${reqId}: completed (${emitted.length} chars, usage=${usage}/${quota || "?"}).`);
  } catch (err) {
    if (err.name === "AbortError") {
      sendJson({ type: "error", request_id: reqId, message: "Cancelled by client." });
      logLine(`Request ${reqId}: cancelled.`);
    } else {
      sendJson({ type: "error", request_id: reqId, message: err.message || String(err) });
      logLine(`Request ${reqId}: ERROR — ${err.message || err}`);
    }
  } finally {
    if (querySession && typeof querySession.destroy === "function") {
      try { querySession.destroy(); } catch {}
    }
    if (workerState.activeReqId === reqId) {
      workerState.activeAbort = null;
      workerState.activeReqId = "";
      $("busy-pill").textContent = "Idle";
    }
  }
}

function connectSocket() {
  if (workerState.reconnectTimer) {
    clearTimeout(workerState.reconnectTimer);
    workerState.reconnectTimer = null;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws/nano-worker`;
  setWsUI("warn", "Connecting…");

  const ws = new WebSocket(url);
  workerState.ws = ws;

  ws.addEventListener("open", () => {
    setWsUI("ok", "Connected to local server");
    logLine(`Connected to ${url}`);
    reportStatus();
    if (workerState.pingTimer) clearInterval(workerState.pingTimer);
    workerState.pingTimer = setInterval(() => sendJson({ type: "ping" }), 20000);
  });

  ws.addEventListener("message", (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === "generate") {
      handleGenerate(msg);
    } else if (msg.type === "cancel") {
      if (workerState.activeAbort && (!msg.request_id || msg.request_id === workerState.activeReqId)) {
        workerState.activeAbort.abort();
      }
    } else if (msg.type === "reset") {
      destroyBaseSession();
      logLine("Base session reset by client.");
    }
  });

  ws.addEventListener("close", (ev) => {
    if (workerState.pingTimer) clearInterval(workerState.pingTimer);
    setWsUI("err", `Disconnected (code ${ev.code}) — reconnecting…`);
    logLine(`Socket closed (code ${ev.code}${ev.reason ? `: ${ev.reason}` : ""}). Retrying in 2s.`);
    workerState.reconnectTimer = setTimeout(connectSocket, 2000);
  });

  ws.addEventListener("error", () => {
    setWsUI("err", "WebSocket error");
  });
}

$("btn-prepare").addEventListener("click", async () => {
  try {
    setNanoUI("warn", "Preparing Gemini Nano…", false);
    await ensureBaseSession("");
  } catch (err) {
    setNanoUI("err", `Prepare failed: ${err.message}`);
    logLine(`Prepare failed: ${err.message}`);
  }
});

$("btn-reset").addEventListener("click", () => {
  destroyBaseSession();
  logLine("Base session cleared locally.");
});

$("btn-clear-log").addEventListener("click", () => {
  $("worker-log").textContent = "";
});

$("btn-wakelock").addEventListener("click", async () => {
  if (!("wakeLock" in navigator)) {
    logLine("Screen Wake Lock API unavailable in this browser.");
    return;
  }
  try {
    if (workerState.wakeLock) {
      await workerState.wakeLock.release();
      workerState.wakeLock = null;
      $("btn-wakelock").textContent = "Keep Screen Awake";
      logLine("Wake Lock released.");
    } else {
      workerState.wakeLock = await navigator.wakeLock.request("screen");
      $("btn-wakelock").textContent = "Release Wake Lock";
      logLine("Wake Lock acquired.");
    }
  } catch (err) {
    logLine(`Wake Lock error: ${err.message}`);
  }
});

(async function init() {
  await checkNanoAvailability();
  connectSocket();
})();
