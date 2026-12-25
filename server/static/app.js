/* Local RAG Library UI — Chrome Built-in AI (LanguageModel) + Ollama fallback */

const state = {
  categories: {},
  catalog: [],
  documents: [],
  nanoStatus: "checking",
  nanoSession: null,
  bridgeStatus: { connected: false, availability: "no_worker" },
  lastPrompt: "",
  activeAbort: null,
  jobTimer: null,
  bridgeTimer: null,
  jobsCollapsed: false,
  selectedFiles: [],
};

const SYSTEM_PROMPT = [
  "You are a concise, technically precise assistant answering questions from a local reference library.",
  "Use ONLY the numbered source excerpts provided in the Context block.",
  "Cite sources inline using bracketed numbers like [1] or [2].",
  "If the Context does not contain enough information, state what is missing clearly instead of guessing.",
].join(" ");

function $(id) {
  return document.getElementById(id);
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, String(v));
  }
  for (const c of children) {
    if (c === null || c === undefined) continue;
    node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

/* Safe minimal Markdown-to-DOM renderer (no raw innerHTML injection) */
function renderSafeMarkdown(container, markdown) {
  container.textContent = "";
  const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const fenceMatch = line.match(/^```(\w*)/);
    if (fenceMatch) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      i++;
      const pre = el("pre", {}, [el("code", { text: codeLines.join("\n") })]);
      container.appendChild(pre);
      continue;
    }
    if (!line.trim()) {
      i++;
      continue;
    }
    const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const tag = `h${Math.min(4, Math.max(2, hMatch[1].length + 1))}`;
      const h = el(tag);
      appendInline(h, hMatch[2]);
      container.appendChild(h);
      i++;
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const ul = el("ul");
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const li = el("li");
        appendInline(li, lines[i].replace(/^\s*[-*]\s+/, ""));
        ul.appendChild(li);
        i++;
      }
      container.appendChild(ul);
      continue;
    }
    const p = el("p");
    appendInline(p, line);
    container.appendChild(p);
    i++;
  }
}

function appendInline(parent, text) {
  // Split on inline code `...` and **bold** safely
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith("`")) {
      parent.appendChild(el("code", { text: tok.slice(1, -1) }));
    } else if (tok.startsWith("**")) {
      parent.appendChild(el("strong", { text: tok.slice(2, -2) }));
    }
    last = m.index + tok.length;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  return data;
}

/* ------------------------------------------------------------------ */
/* Navigation                                                          */
/* ------------------------------------------------------------------ */

function switchView(viewName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${viewName}`);
  });
  if (viewName === "catalog") refreshCatalog();
  if (viewName === "library") refreshDocuments();
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

/* ------------------------------------------------------------------ */
/* Chrome Built-in AI (LanguageModel / Gemini Nano)                    */
/* ------------------------------------------------------------------ */

function setNanoUI(dotClass, text, showDownloadBtn = false) {
  $("nano-dot").className = `dot ${dotClass}`;
  $("nano-label").textContent = text;
  $("btn-download-nano").classList.toggle("hidden", !showDownloadBtn);
}

async function checkChromeAI() {
  if (!("LanguageModel" in self)) {
    state.nanoStatus = "unavailable";
    setNanoUI("warn", "Chrome Built-in AI not detected");
    return;
  }
  try {
    const status = await self.LanguageModel.availability();
    state.nanoStatus = status;
    if (status === "available") {
      setNanoUI("ok", "Gemini Nano: available");
    } else if (status === "downloadable") {
      setNanoUI("warn", "Gemini Nano: downloadable", true);
    } else if (status === "downloading") {
      setNanoUI("warn", "Gemini Nano: downloading…", false);
    } else {
      setNanoUI("err", `Gemini Nano: ${status}`);
    }
  } catch (err) {
    state.nanoStatus = "unavailable";
    setNanoUI("err", `Chrome AI error`);
    console.warn("LanguageModel.availability failed:", err);
  }
}

async function ensureNanoSession() {
  if (state.nanoSession) return state.nanoSession;
  if (!("LanguageModel" in self)) {
    throw new Error("Chrome Built-in AI (LanguageModel) is unavailable in this browser.");
  }
  const session = await self.LanguageModel.create({
    initialPrompts: [{ role: "system", content: SYSTEM_PROMPT }],
    monitor(m) {
      m.addEventListener("downloadprogress", (e) => {
        const pct = ((e.loaded || 0) * 100).toFixed(1);
        setNanoUI("warn", `Downloading Nano: ${pct}%`, false);
      });
    },
  });
  state.nanoSession = session;
  state.nanoStatus = "available";
  setNanoUI("ok", "Gemini Nano: ready");
  return session;
}

$("btn-download-nano").addEventListener("click", async () => {
  try {
    setNanoUI("warn", "Starting Nano download…", false);
    await ensureNanoSession();
  } catch (err) {
    setNanoUI("err", "Download failed");
    alert(`Could not prepare Gemini Nano: ${err.message}`);
  }
});

$("btn-reset-session").addEventListener("click", async () => {
  if (state.nanoSession && typeof state.nanoSession.destroy === "function") {
    try { state.nanoSession.destroy(); } catch {}
  }
  state.nanoSession = null;
  if ($("llm-engine").value === "nano-bridge") {
    try { await apiJson("/api/nano/reset", { method: "POST" }); } catch {}
  }
  $("answer-quota-pill").classList.add("hidden");
  $("answer-output").textContent = "Session reset. Ask a fresh question.";
});

$("llm-engine").addEventListener("change", () => {
  const val = $("llm-engine").value;
  $("ollama-model").classList.toggle("hidden", val !== "ollama");
  $("gemini-model").classList.toggle("hidden", val !== "gemini-api");
});

/* ------------------------------------------------------------------ */
/* Health, stats & dropdown hydration                                  */
/* ------------------------------------------------------------------ */

function populateCategorySelect(selId, includeAll = true) {
  const sel = $(selId);
  const current = sel.value;
  sel.textContent = "";
  if (includeAll) sel.appendChild(el("option", { value: "", text: "All categories" }));
  for (const [slug, label] of Object.entries(state.categories)) {
    sel.appendChild(el("option", { value: slug, text: label }));
  }
  if (current) sel.value = current;
}

async function refreshHealthAndStats() {
  const [health, stats] = await Promise.all([apiJson("/api/health"), apiJson("/api/stats")]);
  state.categories = health.categories || {};

  populateCategorySelect("ask-category", true);
  populateCategorySelect("catalog-filter-cat", true);
  populateCategorySelect("library-filter-cat", true);
  populateCategorySelect("upload-category", false);
  populateCategorySelect("url-category", false);
  $("upload-category").value = "custom";
  $("url-category").value = "custom";

  $("stat-docs").textContent = String(stats.document_count);
  $("stat-chunks").textContent = String(stats.chunk_count);
  $("stat-vectors").textContent = String(stats.embedded_chunk_count);
  $("stat-catalog").textContent = String(stats.catalog_count);

  const emb = health.embeddings || {};
  const embActive = emb.active && emb.active !== "none";
  $("embed-dot").className = `dot ${embActive ? "ok" : "warn"}`;
  $("embed-label").textContent = embActive ? `Vectors: ${emb.active.split(":")[0]}` : "Vectors: BM25-only";

  const hasCalibre = Boolean(health.calibre_path);
  $("calibre-dot").className = `dot ${hasCalibre ? "ok" : "warn"}`;
  $("calibre-label").textContent = hasCalibre ? "Calibre: ready" : "Calibre: missing";

  const ollama = health.ollama || {};
  const oSel = $("ollama-model");
  oSel.textContent = "";
  if (ollama.reachable && ollama.models.length > 0) {
    ollama.models.forEach((m) => oSel.appendChild(el("option", { value: m, text: m })));
    if (ollama.models.includes(ollama.default_model)) oSel.value = ollama.default_model;
  } else {
    oSel.appendChild(el("option", { value: ollama.default_model || "llama3.2:3b", text: "Ollama not running" }));
  }

  updateBridgeUI(health.nano_bridge || { connected: false, availability: "no_worker" });

  const mcp = health.mcp || {};
  $("mcp-dot").className = `dot ${mcp.enabled ? "ok" : "warn"}`;
  $("mcp-label").textContent = mcp.enabled
    ? `MCP /mcp${mcp.auth_required ? " (auth)" : " (tailnet)"}`
    : "MCP: disabled";

  const gem = health.gemini_api || {};
  $("gemini-dot").className = `dot ${gem.configured ? "ok" : "warn"}`;
  $("gemini-label").textContent = gem.configured
    ? `Gemini API: ready`
    : `Gemini API: needs ${gem.api_key_env || "key"}`;
  const gSel = $("gemini-model");
  gSel.textContent = "";
  (gem.available_models || ["gemini-2.5-pro", "gemini-2.5-flash"]).forEach((m) => {
    gSel.appendChild(el("option", { value: m, text: m }));
  });
  if (gem.default_model) gSel.value = gem.default_model;

  $("ask-empty").classList.toggle("hidden", stats.document_count > 0);
}

function updateBridgeUI(bridge) {
  state.bridgeStatus = bridge || { connected: false, availability: "no_worker" };
  const isLocal = ["127.0.0.1", "localhost", "::1"].includes(location.hostname);
  $("worker-link").classList.toggle("hidden", !isLocal);
  if (state.bridgeStatus.connected) {
    const avail = state.bridgeStatus.availability || "unknown";
    const ok = avail === "available";
    const warn = avail === "downloadable" || avail === "downloading" || avail === "unknown";
    $("bridge-dot").className = `dot ${ok ? "ok" : (warn ? "warn" : "err")}`;
    $("bridge-label").textContent = `PC Nano: ${avail}${state.bridgeStatus.busy ? " (busy)" : ""}`;
  } else {
    $("bridge-dot").className = "dot warn";
    $("bridge-label").textContent = "PC Nano: no worker tab";
  }
}

async function refreshBridgeStatus() {
  try {
    const st = await apiJson("/api/nano/status");
    updateBridgeUI(st);
  } catch {}
}

/* ------------------------------------------------------------------ */
/* Ask & Search (RAG)                                                  */
/* ------------------------------------------------------------------ */

function buildUserPrompt(query, contextText) {
  return `Context:\n${contextText}\n\nQuestion: ${query}\n\nAnswer concisely using citations [1], [2], etc.:`;
}

function renderHits(hits, packet, embedStatus) {
  $("hits-count").textContent = String(hits.length);
  $("hits-tokens").textContent = String(packet.tokens_used || 0);
  $("hits-embed-status").textContent = embedStatus || "";
  $("hits-panel").classList.toggle("hidden", hits.length === 0);

  const list = $("hits-list");
  list.textContent = "";
  hits.forEach((hit, idx) => {
    const rankInfo = [
      `score ${hit.score.toFixed(4)}`,
      hit.bm25_rank ? `BM25 #${hit.bm25_rank}` : null,
      hit.vector_rank ? `Vec #${hit.vector_rank}` : null,
    ].filter(Boolean).join(" · ");

    const card = el("div", { class: "hit-card" }, [
      el("div", { class: "hit-head" }, [
        el("div", {}, [
          el("div", { class: "hit-title", text: `[${idx + 1}] ${hit.title}` }),
          el("div", { class: "muted small", text: `${hit.heading || "Body"} · ${hit.category} · ${rankInfo}` }),
        ]),
        el("button", {
          type: "button",
          class: "btn btn-sm btn-ghost",
          text: "View MD",
          onclick: () => openMarkdownViewer(hit.doc_id),
        }),
      ]),
      el("pre", { class: "hit-snippet", text: hit.content }),
    ]);
    list.appendChild(card);
  });
}

async function runWithNano(prompt, abortSignal) {
  const session = await ensureNanoSession();
  const quota = session.inputQuota || 0;
  if (typeof session.measureInputUsage === "function" && quota > 0) {
    try {
      const used = await session.measureInputUsage(prompt);
      const pill = $("answer-quota-pill");
      pill.textContent = `Prompt: ${used} / ${quota} tok`;
      pill.classList.remove("hidden");
      if (used > quota - 150) {
        throw new Error(`Prompt (${used} tok) approaches Nano inputQuota (${quota}). Lower Token Budget or Top K.`);
      }
    } catch (e) {
      if (String(e.message).includes("inputQuota")) throw e;
    }
  }
  const out = $("answer-output");
  let full = "";
  const stream = session.promptStreaming(prompt, { signal: abortSignal });
  for await (const chunk of stream) {
    // Support both delta streams and cumulative streams safely
    if (full && chunk.startsWith(full)) full = chunk;
    else full += chunk;
    renderSafeMarkdown(out, full);
  }
}

async function runWithNanoBridge(prompt, abortSignal) {
  const res = await fetch("/api/nano/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ system_prompt: SYSTEM_PROMPT, prompt }),
    signal: abortSignal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || err.detail || `Bridge HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  const out = $("answer-output");
  let buffer = "";
  let full = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += dec.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      if (!line.trim()) continue;
      let ev;
      try { ev = JSON.parse(line); } catch { continue; }
      if (ev.type === "meta") {
        if (ev.input_quota) {
          const pill = $("answer-quota-pill");
          pill.textContent = `PC Nano: ${ev.input_usage || 0} / ${ev.input_quota} tok`;
          pill.classList.remove("hidden");
        }
      } else if (ev.type === "delta" && ev.text) {
        full += ev.text;
        renderSafeMarkdown(out, full);
      } else if (ev.type === "error") {
        throw new Error(ev.message || "PC Nano worker error");
      }
    }
  }
}

async function runWithGeminiAPI(query, abortSignal) {
  const trace = $("tool-trace");
  trace.textContent = "";
  trace.classList.add("hidden");

  const res = await fetch("/api/gemini/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: query,
      model: $("gemini-model").value || undefined,
      system_prompt: SYSTEM_PROMPT,
    }),
    signal: abortSignal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || err.detail || `Gemini API HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  const out = $("answer-output");
  let buffer = "";
  let full = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += dec.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      if (!line.trim()) continue;
      let ev;
      try { ev = JSON.parse(line); } catch { continue; }
      if (ev.type === "meta") {
        const pill = $("answer-quota-pill");
        const excl = (ev.excluded_categories || []).length
          ? ` · excl: ${ev.excluded_categories.join(",")}`
          : "";
        pill.textContent = `Max tools: ${ev.max_tool_calls}${excl}`;
        pill.classList.remove("hidden");
      } else if (ev.type === "tool") {
        trace.classList.remove("hidden");
        const argPreview = Object.entries(ev.args || {})
          .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
          .join(", ");
        trace.appendChild(el("span", {
          class: "tool-chip",
          text: `#${ev.call_number} ${ev.name}(${argPreview})`,
        }));
      } else if (ev.type === "delta" && ev.text) {
        full += ev.text;
        renderSafeMarkdown(out, full);
      } else if (ev.type === "done") {
        const pill = $("answer-quota-pill");
        if (ev.tool_calls_used !== undefined) {
          pill.textContent = `Tools used: ${ev.tool_calls_used}${ev.tool_cap_reached ? " (cap)" : ""}`;
          pill.classList.remove("hidden");
        }
      } else if (ev.type === "error") {
        throw new Error(ev.message || "Gemini API error");
      }
    }
  }
}

async function runWithOllama(prompt, abortSignal) {
  const res = await fetch("/api/ollama/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: $("ollama-model").value,
      system_prompt: SYSTEM_PROMPT,
      prompt,
    }),
    signal: abortSignal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `Ollama error HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  const out = $("answer-output");
  let full = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    full += dec.decode(value, { stream: true });
    renderSafeMarkdown(out, full);
  }
}

$("ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = $("ask-input").value.trim();
  if (!query) return;

  if (state.activeAbort) state.activeAbort.abort();
  const abortCtrl = new AbortController();
  state.activeAbort = abortCtrl;

  $("btn-ask").disabled = true;
  $("btn-stop").classList.remove("hidden");
  $("answer-panel").classList.remove("hidden");
  $("tool-trace").textContent = "";
  $("tool-trace").classList.add("hidden");
  $("answer-output").textContent = "Searching local index…";
  $("answer-quota-pill").classList.add("hidden");

  try {
    const engine = $("llm-engine").value;
    if (engine === "gemini-api") {
      $("hits-panel").classList.add("hidden");
      $("answer-engine-pill").textContent = `Gemini API: ${$("gemini-model").value}`;
      $("answer-output").textContent = "Querying Gemini Pro with library tools…";
      state.lastPrompt = query;
      await runWithGeminiAPI(query, abortCtrl.signal);
      return;
    }

    const data = await apiJson("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        category: $("ask-category").value || null,
        mode: $("ask-mode").value,
        top_k: Number($("ask-topk").value) || 5,
        token_budget: Number($("ask-budget").value) || 2200,
      }),
      signal: abortCtrl.signal,
    });

    renderHits(data.hits, data.packet, data.embedding_status);
    if (!data.hits.length) {
      $("answer-engine-pill").textContent = "No hits";
      $("answer-output").textContent = "No matching chunks found in the local library yet.";
      return;
    }

    const userPrompt = buildUserPrompt(query, data.packet.context_text);
    state.lastPrompt = `${SYSTEM_PROMPT}\n\n${userPrompt}`;

    if (engine === "none") {
      $("answer-engine-pill").textContent = "Retrieval only";
      $("answer-output").textContent = "Showing top matching excerpts below. Click 'Copy Prompt' to paste into any LLM.";
      return;
    }

    if (engine === "nano") {
      if (state.nanoStatus === "available" || state.nanoStatus === "downloadable") {
        $("answer-engine-pill").textContent = "Chrome Gemini Nano (this device)";
        $("answer-output").textContent = "Generating on-device…";
        await runWithNano(userPrompt, abortCtrl.signal);
      } else if (state.bridgeStatus.connected) {
        $("answer-engine-pill").textContent = "PC Gemini Nano (auto-bridge)";
        $("answer-output").textContent = "Generating on host PC Gemini Nano…";
        await runWithNanoBridge(userPrompt, abortCtrl.signal);
      } else {
        $("answer-engine-pill").textContent = "Retrieval only (Nano unavailable)";
        $("answer-output").textContent = "Chrome Gemini Nano is not available on this device, and no PC Nano worker tab is connected. Open /worker in desktop Chrome on the host PC or switch LLM to Ollama Fallback.";
      }
    } else if (engine === "nano-bridge") {
      $("answer-engine-pill").textContent = "PC Gemini Nano (Bridge)";
      $("answer-output").textContent = "Sending prompt to host PC Gemini Nano…";
      await runWithNanoBridge(userPrompt, abortCtrl.signal);
    } else if (engine === "ollama") {
      $("answer-engine-pill").textContent = `Ollama: ${$("ollama-model").value}`;
      $("answer-output").textContent = "Generating via Ollama…";
      await runWithOllama(userPrompt, abortCtrl.signal);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      $("answer-output").textContent += "\n\n[Stopped]";
    } else {
      $("answer-output").textContent = `Error: ${err.message}`;
    }
  } finally {
    $("btn-ask").disabled = false;
    $("btn-stop").classList.add("hidden");
    state.activeAbort = null;
  }
});

$("btn-stop").addEventListener("click", () => {
  if (state.activeAbort) state.activeAbort.abort();
});

$("btn-copy-prompt").addEventListener("click", async () => {
  if (!state.lastPrompt) return;
  await navigator.clipboard.writeText(state.lastPrompt);
  const b = $("btn-copy-prompt");
  const prev = b.textContent;
  b.textContent = "Copied!";
  setTimeout(() => { b.textContent = prev; }, 1200);
});

/* ------------------------------------------------------------------ */
/* Catalog Manager                                                     */
/* ------------------------------------------------------------------ */

async function refreshCatalog() {
  const data = await apiJson("/api/catalog");
  state.catalog = data.items || [];
  renderCatalog();
}

function renderCatalog() {
  const q = $("catalog-filter-text").value.trim().toLowerCase();
  const cat = $("catalog-filter-cat").value;
  const st = $("catalog-filter-status").value;

  const filtered = state.catalog.filter((item) => {
    if (cat && item.category !== cat) return false;
    if (st && item.status !== st) return false;
    if (q) {
      const hay = `${item.title} ${item.author} ${item.description} ${item.tags.join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const grid = $("catalog-list");
  grid.textContent = "";
  if (!filtered.length) {
    grid.appendChild(el("div", { class: "card muted", text: "No catalog items match your filters." }));
    return;
  }

  for (const item of filtered) {
    const indexed = item.status === "indexed";
    const card = el("article", { class: "cat-card" }, [
      el("div", { class: "panel-head" }, [
        el("h4", { text: item.title }),
        el("span", {
          class: `pill ${indexed ? "ok" : ""}`,
          text: indexed ? `Indexed · ${item.chunk_count}c` : "Not pulled",
        }),
      ]),
      el("div", { class: "cat-meta" }, [
        el("span", { class: "pill", text: item.category_label || item.category }),
        el("span", { class: "pill", text: item.license }),
        el("span", { class: "pill", text: `${item.fetch_type}${item.format ? ` · ${item.format}` : ""}` }),
      ]),
      el("p", { class: "cat-desc", text: item.description || item.notes || "" }),
      item.author ? el("div", { class: "muted small", text: `By ${item.author}` }) : null,
      el("div", { class: "cat-actions" }, [
        el("button", {
          type: "button",
          class: `btn btn-sm ${indexed ? "btn-ghost" : "btn-primary"}`,
          text: indexed ? "Re-pull" : "Pull & Index",
          onclick: () => triggerCatalogPull({ ids: [item.id], force: indexed }),
        }),
        indexed
          ? el("button", {
              type: "button",
              class: "btn btn-sm btn-ghost",
              text: "View MD",
              onclick: () => openMarkdownViewer(item.doc_id),
            })
          : null,
        el("a", {
          href: item.url,
          target: "_blank",
          rel: "noopener noreferrer",
          class: "btn btn-sm btn-ghost",
          text: "Source",
        }),
      ]),
    ]);
    grid.appendChild(card);
  }
}

async function triggerCatalogPull(payload) {
  try {
    await apiJson("/api/catalog/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    startJobPolling();
  } catch (err) {
    alert(`Catalog pull failed: ${err.message}`);
  }
}

$("catalog-filter-text").addEventListener("input", renderCatalog);
$("catalog-filter-cat").addEventListener("change", renderCatalog);
$("catalog-filter-status").addEventListener("change", renderCatalog);

$("btn-catalog-check").addEventListener("click", async () => {
  await apiJson("/api/catalog/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ category: $("catalog-filter-cat").value || null }),
  });
  startJobPolling();
});

$("btn-catalog-pull-cat").addEventListener("click", () => {
  const cat = $("catalog-filter-cat").value;
  if (!cat) {
    alert("Pick a category in the filter dropdown first (or use Pull All Unpulled).");
    return;
  }
  triggerCatalogPull({ category: cat, force: false });
});

$("btn-catalog-pull-all").addEventListener("click", () => {
  if (!confirm("Download, convert, and index all unpulled items in the catalog? This may take several minutes.")) return;
  triggerCatalogPull({ all: true, force: false });
});

/* ------------------------------------------------------------------ */
/* Add Source (Upload + URL)                                           */
/* ------------------------------------------------------------------ */

const dropzone = $("dropzone");
const fileInput = $("file-input");

function updateSelectedFilesUI(files) {
  state.selectedFiles = Array.from(files || []);
  if (!state.selectedFiles.length) {
    $("dropzone-title").textContent = "Drop files here or click to browse";
    $("dropzone-sub").textContent = "Multi-file batch upload supported";
  } else if (state.selectedFiles.length === 1) {
    $("dropzone-title").textContent = state.selectedFiles[0].name;
    $("dropzone-sub").textContent = `${(state.selectedFiles[0].size / 1024).toFixed(1)} KB selected`;
  } else {
    $("dropzone-title").textContent = `${state.selectedFiles.length} files selected`;
    $("dropzone-sub").textContent = state.selectedFiles.map((f) => f.name).slice(0, 4).join(", ");
  }
}

fileInput.addEventListener("change", () => updateSelectedFilesUI(fileInput.files));
["dragenter", "dragover"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer?.files?.length) updateSelectedFilesUI(e.dataTransfer.files);
});

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.selectedFiles.length) {
    alert("Select or drop at least one file first.");
    return;
  }
  const fd = new FormData(e.target);
  fd.delete("files");
  state.selectedFiles.forEach((f) => fd.append("files", f));
  try {
    await apiJson("/api/ingest/upload", { method: "POST", body: fd });
    updateSelectedFilesUI([]);
    fileInput.value = "";
    startJobPolling();
  } catch (err) {
    alert(`Upload failed: ${err.message}`);
  }
});

$("url-mode").addEventListener("change", () => {
  $("crawl-options").classList.toggle("hidden", $("url-mode").value !== "crawl");
});

$("url-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const tags = $("url-tags").value.split(",").map((s) => s.trim()).filter(Boolean);
  try {
    await apiJson("/api/ingest/url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: $("url-input").value.trim(),
        mode: $("url-mode").value,
        category: $("url-category").value,
        title: $("url-title").value.trim(),
        license: $("url-license").value.trim() || "web/check-source",
        tags,
        max_pages: Number($("url-max-pages").value) || 25,
        allowed_prefix: $("url-prefix").value.trim(),
        save_to_catalog: $("url-save-catalog").checked,
      }),
    });
    $("url-input").value = "";
    startJobPolling();
  } catch (err) {
    alert(`URL ingest failed: ${err.message}`);
  }
});

/* ------------------------------------------------------------------ */
/* Library & Markdown Viewer                                           */
/* ------------------------------------------------------------------ */

async function refreshDocuments() {
  const data = await apiJson("/api/documents");
  state.documents = data.documents || [];
  renderDocuments();
}

function renderDocuments() {
  const q = $("library-filter-text").value.trim().toLowerCase();
  const cat = $("library-filter-cat").value;
  const rows = state.documents.filter((d) => {
    if (cat && d.category !== cat) return false;
    if (q) {
      const hay = `${d.title} ${d.author} ${d.tags.join(" ")} ${d.source_ref}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const tbody = $("library-tbody");
  tbody.textContent = "";
  if (!rows.length) {
    tbody.appendChild(el("tr", {}, [
      el("td", { colspan: "7", class: "muted", text: "No documents indexed yet." }),
    ]));
    return;
  }
  for (const d of rows) {
    tbody.appendChild(el("tr", {}, [
      el("td", {}, [
        el("strong", { text: d.title }),
        d.author ? el("div", { class: "muted small", text: d.author }) : null,
      ]),
      el("td", { text: state.categories[d.category] || d.category }),
      el("td", { text: d.source_format || d.converter_used }),
      el("td", { text: String(d.chunk_count) }),
      el("td", { text: d.token_count.toLocaleString() }),
      el("td", { text: d.license }),
      el("td", { class: "actions-cell" }, [
        el("button", {
          type: "button",
          class: "btn btn-sm btn-ghost",
          text: "View MD",
          onclick: () => openMarkdownViewer(d.doc_id),
        }),
        el("button", {
          type: "button",
          class: "btn btn-sm btn-danger",
          text: "Delete",
          onclick: async () => {
            if (!confirm(`Remove "${d.title}" from the index?`)) return;
            const deleteFiles = confirm("Also delete the stored Markdown and raw file from disk?");
            await apiJson(`/api/documents/${encodeURIComponent(d.doc_id)}?delete_files=${deleteFiles}`, {
              method: "DELETE",
            });
            refreshDocuments();
            refreshHealthAndStats();
          },
        }),
      ]),
    ]));
  }
}

$("library-filter-text").addEventListener("input", renderDocuments);
$("library-filter-cat").addEventListener("change", renderDocuments);
$("btn-reindex").addEventListener("click", async () => {
  await apiJson("/api/reindex", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ with_embeddings: true }),
  });
  startJobPolling();
});

async function openMarkdownViewer(docId) {
  try {
    const data = await apiJson(`/api/documents/${encodeURIComponent(docId)}/markdown`);
    $("md-dialog-title").textContent = data.title;
    $("md-dialog-path").textContent = data.markdown_path;
    $("md-dialog-body").textContent = data.content;
    $("md-dialog").showModal();
  } catch (err) {
    alert(`Could not load Markdown: ${err.message}`);
  }
}

$("btn-md-close").addEventListener("click", () => $("md-dialog").close());
$("btn-md-copy").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("md-dialog-body").textContent);
});

/* ------------------------------------------------------------------ */
/* Background Job Polling                                              */
/* ------------------------------------------------------------------ */

async function pollJobsOnce() {
  const data = await apiJson("/api/jobs");
  const jobs = data.jobs || [];
  if (!jobs.length) {
    $("jobs-panel").classList.add("hidden");
    return false;
  }
  $("jobs-panel").classList.remove("hidden");
  const active = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  $("jobs-summary").textContent = active > 0 ? `Background Jobs (${active} active)` : `Background Jobs (${jobs.length} recent)`;

  const list = $("jobs-list");
  list.textContent = "";
  jobs.slice(0, 6).forEach((j) => {
    const tail = (j.logs || []).slice(-6).join("\n");
    list.appendChild(el("div", { class: "job-item" }, [
      el("div", { class: "stat-row" }, [
        el("span", { text: j.label }),
        el("span", { class: `pill ${j.status === "completed" ? "ok" : ""}`, text: j.status }),
      ]),
      tail ? el("pre", { class: "job-log", text: tail }) : null,
    ]));
  });

  if (active === 0) {
    await Promise.all([refreshHealthAndStats(), refreshCatalog(), refreshDocuments()]);
    return false;
  }
  return true;
}

function startJobPolling() {
  if (state.jobTimer) clearInterval(state.jobTimer);
  pollJobsOnce().then((keepGoing) => {
    if (!keepGoing) return;
    state.jobTimer = setInterval(async () => {
      const stillRunning = await pollJobsOnce();
      if (!stillRunning && state.jobTimer) {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
      }
    }, 1500);
  });
}

$("btn-toggle-jobs").addEventListener("click", () => {
  state.jobsCollapsed = !state.jobsCollapsed;
  $("jobs-list").classList.toggle("hidden", state.jobsCollapsed);
});

/* ------------------------------------------------------------------ */
/* Init                                                                */
/* ------------------------------------------------------------------ */

(async function init() {
  await refreshHealthAndStats();
  await checkChromeAI();
  // Auto-select PC Nano Bridge on phones/browsers without local Gemini Nano
  if (state.nanoStatus !== "available" && state.nanoStatus !== "downloadable") {
    $("llm-engine").value = "nano-bridge";
  }
  await pollJobsOnce();
  state.bridgeTimer = setInterval(refreshBridgeStatus, 5000);
})();
