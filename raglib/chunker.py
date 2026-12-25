"""Heading-aware, code-block-safe, token-bounded Markdown chunker for tiny LLMs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .markdown_clean import compute_sha256_text, count_tokens
from .models import ChunkRecord

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")


@dataclass
class _Block:
    heading: str
    text: str
    is_code: bool
    tokens: int


def _parse_blocks(markdown_body: str) -> list[_Block]:
    """Split Markdown into semantic blocks (headings update breadcrumb, code fences stay intact)."""
    lines = markdown_body.replace("\r\n", "\n").split("\n")
    stack: list[tuple[int, str]] = []
    blocks: list[_Block] = []
    buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    def current_heading() -> str:
        return " > ".join(title for _, title in stack)

    def flush_buf(*, is_code: bool = False) -> None:
        raw = "\n".join(buf).strip()
        buf.clear()
        if not raw:
            return
        if raw == "---":
            return
        blocks.append(
            _Block(
                heading=current_heading(),
                text=raw,
                is_code=is_code,
                tokens=count_tokens(raw),
            )
        )

    for line in lines:
        if not in_fence:
            fm = _FENCE_RE.match(line)
            if fm:
                flush_buf(is_code=False)
                in_fence = True
                fence_char = fm.group(1)[0]
                fence_len = len(fm.group(1))
                buf = [line]
                continue

            hm = _HEADING_RE.match(line.strip())
            if hm:
                flush_buf(is_code=False)
                level = len(hm.group(1))
                title = hm.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                continue

            if line.strip() == "":
                flush_buf(is_code=False)
            else:
                buf.append(line)
        else:
            buf.append(line)
            stripped = line.lstrip()
            if (
                stripped
                and stripped[0] == fence_char
                and len(stripped.rstrip()) >= fence_len
                and set(stripped.rstrip()) == {fence_char}
            ):
                flush_buf(is_code=True)
                in_fence = False
                fence_char = ""
                fence_len = 0

    flush_buf(is_code=in_fence)
    return blocks


def _split_oversized_text(text: str, max_tokens: int, *, is_code: bool) -> list[str]:
    """Split a single block that exceeds max_tokens safely."""
    if count_tokens(text) <= max_tokens:
        return [text]

    if is_code:
        lines = text.split("\n")
        open_fence = lines[0] if _FENCE_RE.match(lines[0]) else "```"
        has_close = len(lines) > 1 and _FENCE_RE.match(lines[-1]) is not None
        close_fence = lines[-1] if has_close else "```"
        inner = lines[1:-1] if has_close else lines[1:]
        pieces: list[str] = []
        cur: list[str] = []
        cur_tok = 8
        for ln in inner:
            lt = count_tokens(ln) + 1
            if cur and cur_tok + lt > max_tokens - 16:
                pieces.append("\n".join([open_fence, *cur, close_fence]))
                cur = []
                cur_tok = 8
            cur.append(ln)
            cur_tok += lt
        if cur:
            pieces.append("\n".join([open_fence, *cur, close_fence]))
        return pieces or [text]

    # Prose: split on sentences, then words if needed
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) == 1:
        words = text.split()
        pieces = []
        cur_w: list[str] = []
        cur_tok = 0
        for w in words:
            wt = count_tokens(w) + 1
            if cur_w and cur_tok + wt > max_tokens:
                pieces.append(" ".join(cur_w))
                cur_w = []
                cur_tok = 0
            cur_w.append(w)
            cur_tok += wt
        if cur_w:
            pieces.append(" ".join(cur_w))
        return pieces

    pieces = []
    cur_s: list[str] = []
    cur_tok = 0
    for s in sentences:
        st = count_tokens(s) + 1
        if st > max_tokens:
            if cur_s:
                pieces.append(" ".join(cur_s))
                cur_s = []
                cur_tok = 0
            # Fallback word split for giant single sentence
            words = s.split()
            wbuf: list[str] = []
            wtok = 0
            for w in words:
                wt = count_tokens(w) + 1
                if wbuf and wtok + wt > max_tokens:
                    pieces.append(" ".join(wbuf))
                    wbuf = []
                    wtok = 0
                wbuf.append(w)
                wtok += wt
            if wbuf:
                pieces.append(" ".join(wbuf))
            continue
        if cur_s and cur_tok + st > max_tokens:
            pieces.append(" ".join(cur_s))
            cur_s = []
            cur_tok = 0
        cur_s.append(s)
        cur_tok += st
    if cur_s:
        pieces.append(" ".join(cur_s))
    return pieces


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not text:
        return ""
    if "```" in text or "~~~" in text:
        return ""
    words = text.split()
    if len(words) < 12:
        return ""
    # Approximate word count for overlap (~0.75 words/token)
    take = max(10, int(overlap_tokens * 0.75))
    return " ".join(words[-take:])


def chunk_markdown(
    doc_id: str,
    markdown_body: str,
    *,
    title: str = "",
    target_tokens: int = 400,
    max_tokens: int = 550,
    min_tokens: int = 80,
    overlap_tokens: int = 60,
    include_breadcrumb: bool = True,
) -> list[ChunkRecord]:
    """Chunk Markdown cleanly along headings and paragraph/code boundaries."""
    raw_blocks = _parse_blocks(markdown_body)
    if not raw_blocks:
        return []

    # Expand any oversized block first
    blocks: list[_Block] = []
    for blk in raw_blocks:
        if blk.tokens <= max_tokens:
            blocks.append(blk)
        else:
            for piece in _split_oversized_text(blk.text, max_tokens=max_tokens, is_code=blk.is_code):
                blocks.append(
                    _Block(
                        heading=blk.heading,
                        text=piece,
                        is_code=blk.is_code,
                        tokens=count_tokens(piece),
                    )
                )

    raw_chunks: list[tuple[str, str]] = []  # (heading, body)
    cur_heading = blocks[0].heading
    cur_parts: list[str] = []
    cur_tok = 0

    def flush(next_heading: str | None = None, *, carry_overlap: bool = False) -> str:
        if not cur_parts:
            return ""
        body = "\n\n".join(cur_parts).strip()
        raw_chunks.append((cur_heading, body))
        overlap = _tail_overlap(cur_parts[-1], overlap_tokens) if carry_overlap else ""
        cur_parts.clear()
        return overlap

    for blk in blocks:
        same_section = blk.heading == cur_heading
        if cur_parts and not same_section and cur_tok >= min_tokens:
            flush(blk.heading, carry_overlap=False)
            cur_heading = blk.heading
            cur_tok = 0
        elif cur_parts and cur_tok + blk.tokens > target_tokens:
            # Allow slight stretch up to max_tokens to keep small code blocks attached
            if not (blk.is_code and cur_tok + blk.tokens <= max_tokens):
                overlap = flush(blk.heading, carry_overlap=same_section)
                cur_heading = blk.heading
                if overlap:
                    cur_parts.append(overlap)
                    cur_tok = count_tokens(overlap)
                else:
                    cur_tok = 0

        if not cur_parts:
            cur_heading = blk.heading
        cur_parts.append(blk.text)
        cur_tok += blk.tokens

    if cur_parts:
        last_body = "\n\n".join(cur_parts).strip()
        # Merge tiny final chunk into previous if it stays within max_tokens
        if (
            raw_chunks
            and count_tokens(last_body) < min_tokens
            and raw_chunks[-1][0] == cur_heading
            and count_tokens(raw_chunks[-1][1]) + count_tokens(last_body) <= max_tokens
        ):
            prev_h, prev_b = raw_chunks[-1]
            raw_chunks[-1] = (prev_h, f"{prev_b}\n\n{last_body}")
        else:
            raw_chunks.append((cur_heading, last_body))

    records: list[ChunkRecord] = []
    for idx, (heading, body) in enumerate(raw_chunks):
        prefix = ""
        if include_breadcrumb and (title or heading):
            crumb = f"{title} > {heading}" if (title and heading and heading != title) else (heading or title)
            prefix = f"[Section: {crumb}]\n\n"
        content = f"{prefix}{body}"
        tok = count_tokens(content)
        records.append(
            ChunkRecord(
                chunk_id=f"{doc_id}::c{idx:05d}",
                doc_id=doc_id,
                chunk_index=idx,
                heading=heading or title,
                content=content,
                token_count=tok,
                char_count=len(content),
                content_hash=compute_sha256_text(content),
            )
        )
    return records
