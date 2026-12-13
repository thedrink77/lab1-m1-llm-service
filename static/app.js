/* Lab 1 M1 — temporary playground UI
 * Same-origin frontend: it talks to /health, /chat and /extract on this server.
 */
(() => {
  "use strict";

  const API_BASE = String(window.API_BASE_URL || "").replace(/\/+$/, "");
  const PROVIDER_LABELS = {
    gemini: "Gemini",
    groq: "Groq",
    nvidia: "NVIDIA",
  };
  const EXTRACT_EXAMPLES = [
    "Rahul paid 500 rupees on 3 Dec",
    "Invoice INV-204: Priya Nair paid 1,450.50 rupees on 07/03/2025",
    "Ankit bought headphones for $59.99 on March 12, 2026",
  ];

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const els = {
    status: $("#status"),
    statusText: $("#statusText"),
    messages: $("#messages"),
    welcome: $("#welcome"),
    chatForm: $("#chatForm"),
    messageInput: $("#messageInput"),
    sendBtn: $("#sendBtn"),
    stopBtn: $("#stopBtn"),
    clearBtn: $("#clearBtn"),
    tabs: $$(".tab"),
    chatView: $("#chatView"),
    answerView: $("#answerView"),
    answerMessages: $("#answerMessages"),
    answerWelcome: $("#answerWelcome"),
    answerForm: $("#answerForm"),
    answerInput: $("#answerInput"),
    answerSendBtn: $("#answerSendBtn"),
    extractView: $("#extractView"),
    extractForm: $("#extractForm"),
    extractInput: $("#extractInput"),
    extractBtn: $("#extractBtn"),
    extractExample: $("#extractExample"),
    extractResult: $("#extractResult"),
    pipeline: $("#pipeline"),
    providerCount: $("#providerCount"),
    cacheState: $("#cacheState"),
    cacheEntries: $("#cacheEntries"),
    cacheHitRate: $("#cacheHitRate"),
    ragState: $("#ragState"),
    ragThreshold: $("#ragThreshold"),
    copyCurl: $("#copyCurl"),
    coldStart: $("#coldStart"),
    toast: $("#toast"),
  };

  const state = {
    health: null,
    healthSignature: "",
    chatAbort: null,
    chatSeq: 0,
    answerSeq: 0,
    answerBusy: false,
    answerHistory: [],
    busy: false,
    tab: "chat",
    coldTimer: null,
    toastTimer: null,
    extractExampleIndex: 0,
    lastHealthAt: 0,
    scrollPinned: true,
    answerScrollPinned: true,
  };

  function apiPath(path) {
    return `${API_BASE}${path}`;
  }

  function providerLabel(name) {
    return PROVIDER_LABELS[String(name).toLowerCase()] || String(name);
  }

  function formatLatency(ms) {
    const value = Number(ms);
    if (!Number.isFinite(value) || value < 0) return "";
    if (value === 0) return "0 ms";
    if (value < 1000) return `${Math.round(value)} ms`;
    return `${(value / 1000).toFixed(2)} s`;
  }

  function timeLabel(date = new Date()) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function createEl(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function makePill(label, kind = "") {
    const pill = createEl("span", `meta-pill${kind ? ` meta-pill--${kind}` : ""}`, label);
    return pill;
  }

  function showToast(message) {
    window.clearTimeout(state.toastTimer);
    els.toast.textContent = message;
    els.toast.hidden = false;
    state.toastTimer = window.setTimeout(() => {
      els.toast.hidden = true;
    }, 3000);
  }

  /* ------------------------------------------------------------------ */
  /* Small safe Markdown renderer                                        */
  /* ------------------------------------------------------------------ */

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function inlineMarkdown(source) {
    const codeTokens = [];
    let value = String(source).replace(/`([^`\n]+)`/g, (_match, code) => {
      codeTokens.push(`<code>${escapeHtml(code)}</code>`);
      return `\u0000CODE${codeTokens.length - 1}\u0000`;
    });

    value = escapeHtml(value);
    value = value.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_match, label, url) =>
        `<a href="${url}" target="_blank" rel="noreferrer noopener">${label}</a>`,
    );
    value = value.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    value = value.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    value = value.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    value = value.replace(/\u0000CODE(\d+)\u0000/g, (_match, index) => codeTokens[index]);
    return value;
  }

  function renderMarkdown(raw) {
    const fences = [];
    let source = String(raw ?? "").replace(
      /```([^\n`]*)\n?([\s\S]*?)```/g,
      (_match, _language, code) => {
        fences.push(code);
        return `\n\n@@FENCE${fences.length - 1}@@\n\n`;
      },
    );

    source = source.replace(/\r\n?/g, "\n");
    const lines = source.split("\n");
    const output = [];
    let paragraph = [];
    let listTag = null;

    const closeParagraph = () => {
      if (!paragraph.length) return;
      output.push(`<p>${inlineMarkdown(paragraph.join("\n")).replace(/\n/g, "<br>")}</p>`);
      paragraph = [];
    };

    const closeList = () => {
      if (!listTag) return;
      output.push(`</${listTag}>`);
      listTag = null;
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const fence = /^@@FENCE(\d+)@@$/.exec(trimmed);

      if (fence) {
        closeParagraph();
        closeList();
        output.push(`<pre><code>${escapeHtml(fences[Number(fence[1])] ?? "")}</code></pre>`);
        continue;
      }

      if (!trimmed) {
        closeParagraph();
        closeList();
        continue;
      }

      const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (heading) {
        closeParagraph();
        closeList();
        const level = Math.min(4, Math.max(2, heading[1].length));
        output.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
        continue;
      }

      if (/^([-*_])\1{2,}$/.test(trimmed)) {
        closeParagraph();
        closeList();
        output.push("<hr />");
        continue;
      }

      const unordered = /^[-*+]\s+(.+)$/.exec(trimmed);
      const ordered = /^\d+[.)]\s+(.+)$/.exec(trimmed);
      if (unordered || ordered) {
        closeParagraph();
        const wanted = unordered ? "ul" : "ol";
        if (listTag !== wanted) {
          closeList();
          output.push(`<${wanted}>`);
          listTag = wanted;
        }
        output.push(`<li>${inlineMarkdown((unordered || ordered)[1])}</li>`);
        continue;
      }

      if (trimmed.startsWith(">")) {
        closeParagraph();
        closeList();
        output.push(`<blockquote>${inlineMarkdown(trimmed.replace(/^>\s?/, ""))}</blockquote>`);
        continue;
      }

      closeList();
      paragraph.push(trimmed);
    }

    closeParagraph();
    closeList();
    return output.join("") || "<p></p>";
  }

  /* ------------------------------------------------------------------ */
  /* Health + fallback chain                                             */
  /* ------------------------------------------------------------------ */

  function setStatus(kind, text, title = "") {
    els.status.classList.remove("status--idle", "status--ok", "status--warn", "status--error");
    els.status.classList.add(`status--${kind}`);
    els.statusText.textContent = text;
    els.status.title = title || text;
  }

  function armColdStart() {
    window.clearTimeout(state.coldTimer);
    state.coldTimer = window.setTimeout(() => {
      if (!state.health) els.coldStart.hidden = false;
    }, 4500);
  }

  function disarmColdStart() {
    window.clearTimeout(state.coldTimer);
    els.coldStart.hidden = true;
  }

  function buildPipeline(health) {
    const providersByName = new Map((health.providers || []).map((p) => [p.name, p]));
    const order = health.fallback_order || [];
    const signature = JSON.stringify(
      order.map((name) => {
        const item = providersByName.get(name) || {};
        return [name, item.label, item.model, item.configured, item.in_fallback_chain];
      }),
    );

    if (signature === state.healthSignature) return;
    state.healthSignature = signature;
    els.pipeline.replaceChildren();

    order.forEach((name, index) => {
      const provider = providersByName.get(name) || { name, configured: false };
      const item = createEl("li");
      item.dataset.provider = name;
      if (!provider.configured) item.classList.add("is-disabled");

      const node = createEl("span", "pipeline-node", String(index + 1));
      const text = createEl("div");
      const title = createEl("strong", "", provider.label || providerLabel(name));
      const model = createEl("small", "", provider.model || "");
      model.title = provider.model || "";
      text.append(title, model);

      const status = createEl(
        "span",
        "pipeline-state",
        provider.configured ? "ready" : "no key",
      );
      item.append(node, text, status);
      els.pipeline.append(item);
    });
  }

  function setPipelineState(name, label, className = "") {
    const item = $$("li", els.pipeline).find((node) => node.dataset.provider === name);
    if (!item) return;
    item.classList.remove("is-active", "is-used", "is-failed", "is-stopped");
    if (className) item.classList.add(className);
    const status = $(".pipeline-state", item);
    if (status) status.textContent = label;
  }

  function resetPipeline() {
    $$("li", els.pipeline).forEach((item) => {
      item.classList.remove("is-active", "is-used", "is-failed", "is-stopped");
      const status = $(".pipeline-state", item);
      if (status) status.textContent = item.classList.contains("is-disabled") ? "no key" : "ready";
      item.removeAttribute("title");
    });
  }

  function markPipeline(attempts = [], provider = null, options = {}) {
    attempts.forEach((attempt) => {
      setPipelineState(attempt.provider, "failed", "is-failed");
      const item = $$("li", els.pipeline).find((node) => node.dataset.provider === attempt.provider);
      if (item) item.title = attempt.error || "Provider failed";
    });

    if (provider) {
      const label = options.cached ? "cache" : options.final ? "used" : "active";
      setPipelineState(provider, label, options.cached || options.final ? "is-used" : "is-active");
    }
  }

  function renderHealth(health) {
    const providers = health.providers || [];
    const active = providers.filter((p) => p.in_fallback_chain);
    const configured = active.filter((p) => p.configured);
    const cache = health.cache || {};
    const rag = health.rag || {};

    els.providerCount.textContent = `${configured.length}/${active.length}`;
    els.cacheState.textContent = cache.enabled ? "On" : "Off";
    els.cacheEntries.textContent = String(cache.entries ?? "—");
    els.cacheHitRate.textContent =
      typeof cache.hit_rate === "number" ? `${Math.round(cache.hit_rate * 100)}%` : "—";

    if (els.ragState) {
      if (!rag.enabled) {
        els.ragState.textContent = "Off";
      } else if (rag.index_loaded) {
        els.ragState.textContent = `${rag.chunks ?? 0} chunks`;
      } else {
        els.ragState.textContent = "Missing";
      }
    }
    if (els.ragThreshold) {
      els.ragThreshold.textContent =
        typeof rag.gate_threshold === "number" ? rag.gate_threshold.toFixed(2) : "—";
    }

    buildPipeline(health);

    if (!configured.length) {
      setStatus("error", "No providers configured", "Add at least one API key to the server");
    } else if (configured.length < active.length) {
      setStatus(
        "warn",
        `${configured.length}/${active.length} providers configured`,
        `Configured: ${configured.map((p) => p.label || providerLabel(p.name)).join(", ")}`,
      );
    } else {
      setStatus(
        "ok",
        `${configured.length} providers configured`,
        `Fallback order: ${(health.fallback_order || []).join(" → ")}`,
      );
    }
  }

  async function loadHealth({ initial = false } = {}) {
    if (initial) armColdStart();
    try {
      const response = await fetch(apiPath("/health"), {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!response.ok) throw new Error(`Health check failed (${response.status})`);
      const health = await response.json();
      state.health = health;
      state.lastHealthAt = Date.now();
      renderHealth(health);
    } catch (error) {
      if (state.health) {
        setStatus("warn", "Health check failed", error.message);
      } else {
        setStatus("error", "Service unreachable", error.message);
      }
    } finally {
      if (initial) disarmColdStart();
    }
  }

  function scheduleHealthRefresh() {
    window.setTimeout(() => {
      if (document.visibilityState === "visible") loadHealth();
    }, 450);
  }

  /* ------------------------------------------------------------------ */
  /* Chat                                                               */
  /* ------------------------------------------------------------------ */

  function scrollToBottom(force = false, box = els.messages, pinned = state.scrollPinned) {
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 150;
    if (!force && !pinned && !nearBottom) return;
    window.requestAnimationFrame(() => {
      box.scrollTop = box.scrollHeight;
    });
  }

  function addUserMessage(
    text,
    { messages = els.messages, welcome = els.welcome, pinned = state.scrollPinned } = {},
  ) {
    welcome.hidden = true;
    const article = createEl("article", "message message--user");
    const avatar = createEl("span", "message-avatar", "YOU");
    const main = createEl("div", "message-main");
    const head = createEl("div", "message-head");
    head.append(createEl("span", "message-role", "You"), createEl("span", "message-time", timeLabel()));
    const body = createEl("div", "message-body");
    body.textContent = text;
    main.append(head, body);
    article.append(avatar, main);
    messages.append(article);
    scrollToBottom(true, messages, pinned);
    return article;
  }

  function addAssistantMessage({
    messages = els.messages,
    welcome = els.welcome,
    pinned = state.scrollPinned,
    thinkingLabel = "Finding the best available model…",
  } = {}) {
    welcome.hidden = true;
    const article = createEl("article", "message message--assistant");
    const avatar = createEl("span", "message-avatar", "AI");
    const main = createEl("div", "message-main");
    const head = createEl("div", "message-head");
    const role = createEl("span", "message-role", "Assistant");
    const time = createEl("span", "message-time", timeLabel());
    const meta = createEl("div", "message-meta");
    const copy = createEl("button", "copy-btn", "copy");
    copy.type = "button";
    copy.hidden = true;
    copy.setAttribute("aria-label", "Copy this answer");
    head.append(role, time, meta, copy);

    const body = createEl("div", "message-body");
    const thinking = createEl("div", "thinking");
    const dots = createEl("span", "thinking-dots");
    dots.append(createEl("span"), createEl("span"), createEl("span"));
    const thinkingText = createEl("span", "", thinkingLabel);
    thinking.append(dots, thinkingText);
    body.append(thinking);

    main.append(head, body);
    article.append(avatar, main);
    messages.append(article);
    scrollToBottom(true, messages, pinned);

    const context = {
      article,
      main,
      body,
      meta,
      copy,
      thinkingText,
      answer: "",
      copyValue: "",
      started: false,
      finished: false,
      provider: null,
      attempts: [],
    };

    copy.addEventListener("click", async () => {
      const payload = context.copyValue || context.answer;
      if (!payload) return;
      await copyText(payload);
      showToast("Answer copied.");
    });

    return context;
  }

  function setAssistantMeta(context, { provider, cached, attempts = [], latencyMs, stateLabel } = {}) {
    context.meta.replaceChildren();
    if (provider) {
      context.provider = provider;
      context.meta.append(makePill(providerLabel(provider), "provider"));
    }
    if (cached) context.meta.append(makePill("cache hit", "cache"));
    if (attempts.length) {
      const failedNames = attempts.map((item) => providerLabel(item.provider)).join(", ");
      const pill = makePill(
        `${attempts.length} fallback${attempts.length === 1 ? "" : "s"}`,
        "warn",
      );
      pill.title = `${failedNames} failed. The service moved to the next provider.`;
      context.meta.append(pill);
    }
    if (latencyMs !== undefined && latencyMs !== null) {
      context.meta.append(makePill(formatLatency(latencyMs)));
    }
    if (stateLabel) context.meta.append(makePill(stateLabel, "warn"));
  }

  function appendToken(context, token) {
    if (!context.started) {
      context.started = true;
      context.body.replaceChildren();
      context.body.classList.add("is-streaming");
      context.thinkingText = null;
    }
    context.answer += token;
    context.body.textContent = context.answer;
    scrollToBottom();
  }

  function finalizeAssistant(context) {
    if (context.finished) return;
    context.finished = true;
    context.body.classList.remove("is-streaming");
    context.body.innerHTML = renderMarkdown(context.answer || "No content was returned.");
    if (!context.answer) context.answer = "No content was returned.";
    context.copy.hidden = false;
    scrollToBottom();
  }

  function failAssistant(context, message, attempts = []) {
    context.body.classList.remove("is-streaming");
    if (context.answer) {
      finalizeAssistant(context);
      const note = createEl("div", "error-card");
      note.append(
        createEl("strong", "", "The stream ended early"),
        createEl("p", "", message || "The connection closed before the answer finished."),
      );
      context.main.append(note);
      return;
    }

    context.body.replaceChildren();
    const card = createEl("div", "error-card");
    card.append(
      createEl("strong", "", "The answer could not be generated"),
      createEl("p", "", message || "All providers failed for this request."),
    );
    if (attempts.length) {
      const list = createEl("ul");
      attempts.forEach((attempt) => {
        list.append(
          createEl("li", "", `${providerLabel(attempt.provider)}: ${attempt.error || "failed"}`),
        );
      });
      card.append(list);
    }
    context.body.append(card);
    setAssistantMeta(context, {
      provider: context.provider,
      attempts,
      stateLabel: "failed",
    });
    scrollToBottom();
  }

  function setBusy(busy) {
    state.busy = busy;
    els.sendBtn.disabled = busy;
    els.stopBtn.hidden = !busy;
    els.messageInput.setAttribute("aria-busy", String(busy));
  }

  function parseSSEBlock(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return null;
    const data = dataLines.join("\n");
    try {
      return { event: eventName, data: JSON.parse(data) };
    } catch {
      return null;
    }
  }

  async function readError(response) {
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      // The server may return an empty or non-JSON error body.
    }
    const detail = payload && payload.detail;
    if (typeof detail === "string") {
      return { message: detail, attempts: [] };
    }
    if (detail && typeof detail === "object") {
      return {
        message: detail.error || `Request failed (HTTP ${response.status}).`,
        attempts: Array.isArray(detail.attempts) ? detail.attempts : [],
      };
    }
    return { message: `Request failed (HTTP ${response.status}).`, attempts: [] };
  }

  async function streamChat(message, signal, onEvent) {
    const response = await fetch(apiPath("/chat"), {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ message }),
      signal,
    });

    if (!response.ok) {
      const error = await readError(response);
      const wrapped = new Error(error.message);
      wrapped.attempts = error.attempts;
      throw wrapped;
    }
    if (!response.body) throw new Error("This browser cannot read streaming responses.");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const consume = (block) => {
      const event = parseSSEBlock(block);
      if (event) onEvent(event.event, event.data);
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          consume(buffer.slice(0, boundary));
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) consume(buffer);
    } finally {
      try {
        await reader.cancel();
      } catch {
        // The stream is already closed.
      }
    }
  }

  function handleChatEvent(eventName, data, context) {
    if (eventName === "meta") {
      context.attempts = Array.isArray(data.attempts) ? data.attempts : [];
      context.provider = data.provider;
      setAssistantMeta(context, {
        provider: data.provider,
        cached: Boolean(data.cached),
        attempts: context.attempts,
      });
      markPipeline(context.attempts, data.provider, { cached: Boolean(data.cached) });
      if (context.thinkingText) {
        context.thinkingText.textContent = data.cached
          ? "Replaying the cached answer…"
          : `Generating with ${providerLabel(data.provider)}…`;
      }
    } else if (eventName === "token") {
      if (typeof data.token === "string") appendToken(context, data.token);
    } else if (eventName === "done") {
      context.provider = data.provider || context.provider;
      context.attempts = Array.isArray(data.attempts) ? data.attempts : context.attempts;
      finalizeAssistant(context);
      setAssistantMeta(context, {
        provider: context.provider,
        cached: Boolean(data.cached),
        attempts: context.attempts,
        latencyMs: data.latency_ms,
      });
      markPipeline(context.attempts, context.provider, {
        cached: Boolean(data.cached),
        final: true,
      });
    } else if (eventName === "error") {
      const error = new Error(data.message || "All providers failed.");
      error.attempts = Array.isArray(data.attempts) ? data.attempts : [];
      throw error;
    }
  }

  async function runAssistant(question) {
    const seq = ++state.chatSeq;
    const context = addAssistantMessage();
    const abort = new AbortController();
    state.chatAbort = abort;
    setBusy(true);
    resetPipeline();

    try {
      await streamChat(question, abort.signal, (eventName, data) => {
        if (seq !== state.chatSeq) return;
        handleChatEvent(eventName, data, context);
      });
      if (seq === state.chatSeq) {
        finalizeAssistant(context);
        markPipeline(context.attempts, context.provider, { final: true });
      }
    } catch (error) {
      if (seq !== state.chatSeq) return;
      if (error.name === "AbortError") {
        context.body.classList.remove("is-streaming");
        if (context.answer) {
          finalizeAssistant(context);
        } else {
          context.body.replaceChildren();
          const stopped = createEl("div", "thinking", "Generation stopped.");
          context.body.append(stopped);
        }
        setAssistantMeta(context, {
          provider: context.provider,
          attempts: context.attempts,
          stateLabel: "stopped",
        });
        markPipeline(context.attempts, null);
        if (context.provider) {
          setPipelineState(context.provider, "stopped", "is-stopped");
        }
        showToast("Generation stopped.");
      } else {
        failAssistant(context, error.message, error.attempts || []);
        showToast(error.message || "The request failed.");
      }
    } finally {
      if (seq === state.chatSeq) {
        state.chatAbort = null;
        setBusy(false);
        scheduleHealthRefresh();
      }
    }
  }

  async function sendChatMessage(rawText) {
    const text = String(rawText || "").trim();
    if (!text) return;
    if (state.busy) {
      showToast("Wait for the current answer to finish, or press Stop.");
      return;
    }

    state.scrollPinned = true;
    addUserMessage(text);
    els.messageInput.value = "";
    resizeComposer();
    await runAssistant(text);
  }

  /* ------------------------------------------------------------------ */
  /* Syllabus Q&A (/answer)                                             */
  /* ------------------------------------------------------------------ */

  function setAnswerBusy(busy) {
    state.answerBusy = busy;
    els.answerSendBtn.disabled = busy;
    els.answerInput.setAttribute("aria-busy", String(busy));
  }

  function renderCitations(container, citations) {
    if (!Array.isArray(citations) || !citations.length) return;
    const wrap = createEl("div", "answer-citations");
    wrap.append(createEl("span", "answer-citations-label", "Sources"));
    citations.forEach((citation) => {
      const card = createEl("div", "citation-card");
      const head = createEl("div", "citation-head");
      head.append(
        createEl("span", "citation-source", String(citation.source || "Syllabus")),
        createEl("span", "citation-page", `p.${citation.page}`),
      );
      const quote = createEl("p", "citation-quote", String(citation.quote || ""));
      card.append(head, quote);
      wrap.append(card);
    });
    container.append(wrap);
  }

  async function askDocument(rawQuestion) {
    const question = String(rawQuestion || "").trim();
    if (!question) return;
    if (state.answerBusy) {
      showToast("Wait for the current syllabus answer to finish.");
      return;
    }

    const seq = ++state.answerSeq;
    state.answerScrollPinned = true;
    addUserMessage(question, {
      messages: els.answerMessages,
      welcome: els.answerWelcome,
      pinned: state.answerScrollPinned,
    });
    els.answerInput.value = "";
    resizeComposer(els.answerInput);

    const context = addAssistantMessage({
      messages: els.answerMessages,
      welcome: els.answerWelcome,
      pinned: state.answerScrollPinned,
      thinkingLabel: "Searching syllabus chunks and reranking…",
    });
    const historySnapshot = state.answerHistory.slice(-12);
    const started = performance.now();
    setAnswerBusy(true);
    resetPipeline();

    try {
      const response = await fetch(apiPath("/answer"), {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question, history: historySnapshot }),
      });

      if (seq !== state.answerSeq) return;

      if (!response.ok) {
        const error = await readError(response);
        failAssistant(context, error.message, error.attempts || []);
        showToast(error.message);
        return;
      }

      const data = await response.json();
      if (seq !== state.answerSeq) return;

      const provider = response.headers.get("X-Provider") || "";
      const cached = response.headers.get("X-Cache") === "HIT";
      const latencyHeader = Number(response.headers.get("X-Latency-Ms"));
      const latencyMs = Number.isFinite(latencyHeader)
        ? latencyHeader
        : Math.round(performance.now() - started);
      const gateRaw = response.headers.get("X-Gate-Score");
      const gateValue = gateRaw !== null ? Number(gateRaw) : NaN;

      context.answer = String(data.answer || "");
      const citations = Array.isArray(data.citations) ? data.citations : [];
      context.copyValue = citations.length
        ? `${context.answer}\n\nSources:\n${citations
            .map((item) => `- ${item.source} (p.${item.page}): "${item.quote}"`)
            .join("\n")}`
        : context.answer;

      finalizeAssistant(context);
      setAssistantMeta(context, {
        provider: provider === "gate" ? "" : provider,
        cached,
        latencyMs,
      });

      if (provider === "gate") {
        context.meta.prepend(makePill("gate", "warn"));
      }
      if (Number.isFinite(gateValue)) {
        context.meta.append(
          makePill(`score ${gateValue.toFixed(2)}`, data.found ? "mint" : "warn"),
        );
      }

      if (!data.found) {
        const note = createEl(
          "div",
          "answer-idk-note",
          provider === "gate"
            ? "Gate refused below threshold · answer model skipped"
            : "Not found in the indexed syllabus excerpts",
        );
        context.main.append(note);
        resetPipeline();
      } else {
        renderCitations(context.main, citations);
        if (provider && provider !== "gate") {
          markPipeline([], provider, { cached, final: true });
        }
      }

      state.answerHistory.push(
        { role: "user", content: question },
        { role: "assistant", content: context.answer },
      );
      if (state.answerHistory.length > 12) {
        state.answerHistory = state.answerHistory.slice(-12);
      }
      scrollToBottom(true, els.answerMessages, state.answerScrollPinned);
    } catch (error) {
      if (seq !== state.answerSeq) return;
      failAssistant(context, error.message || "The syllabus request failed.");
      showToast(error.message || "The syllabus request failed.");
    } finally {
      if (seq === state.answerSeq) {
        setAnswerBusy(false);
        scheduleHealthRefresh();
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* Extract                                                            */
  /* ------------------------------------------------------------------ */

  function missingValue(value) {
    return value === null || value === undefined || value === "";
  }

  function displayAmount(value) {
    if (missingValue(value)) return "Not found";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 }).format(number);
  }

  function renderExtractResult(data, metadata) {
    els.extractResult.classList.remove("is-empty");
    els.extractResult.replaceChildren();

    const head = createEl("div", "extract-result-head");
    head.append(createEl("span", "eyebrow", "Extracted result"));
    if (metadata.provider) {
      head.append(makePill(providerLabel(metadata.provider), "provider"));
    }
    if (metadata.cached) head.append(makePill("cache hit", "cache"));
    if (metadata.latencyMs !== undefined) {
      head.append(makePill(formatLatency(metadata.latencyMs)));
    }

    function appendFields(container, payment) {
      const rows = [
        ["Name", missingValue(payment.name) ? null : String(payment.name)],
        ["Amount", displayAmount(payment.amount)],
        ["Date", missingValue(payment.date) ? "Not found" : String(payment.date)],
      ];
      rows.forEach(([label, value]) => {
        const field = createEl("div", "extract-field");
        const strong = createEl("strong", value === "Not found" ? "is-missing" : "", value);
        field.append(createEl("span", "", label), strong);
        container.append(field);
      });
    }

    const payments = Array.isArray(data.payments) ? data.payments : [];
    if (payments.length > 1) {
      const stack = createEl("div", "extract-payments");
      payments.forEach((payment, index) => {
        const group = createEl("div", "extract-payment");
        group.append(createEl("div", "extract-payment-label", `Payment ${index + 1}`));
        const fields = createEl("div", "extract-fields");
        appendFields(fields, payment);
        group.append(fields);
        stack.append(group);
      });
      els.extractResult.append(head, stack);
    } else {
      const fields = createEl("div", "extract-fields");
      appendFields(fields, payments[0] || data);
      els.extractResult.append(head, fields);
    }

    if (Array.isArray(data.warnings) && data.warnings.length) {
      const warningBox = createEl("div", "extract-warnings");
      warningBox.append(createEl("strong", "", "Validation notes"));
      const list = createEl("ul");
      data.warnings.forEach((warning) => {
        list.append(createEl("li", "", String(warning)));
      });
      warningBox.append(list);
      els.extractResult.append(warningBox);
    }

    const details = createEl("details", "raw-json");
    details.append(createEl("summary", "", "View raw JSON"));
    details.append(createEl("pre", "", JSON.stringify(data, null, 2)));

    els.extractResult.append(details);
  }

  function renderExtractError(message, attempts = []) {
    els.extractResult.classList.remove("is-empty");
    els.extractResult.replaceChildren();
    const card = createEl("div", "error-card");
    card.append(
      createEl("strong", "", "Extraction failed"),
      createEl("p", "", message || "All providers failed for this request."),
    );
    if (attempts.length) {
      const list = createEl("ul");
      attempts.forEach((attempt) => {
        list.append(
          createEl("li", "", `${providerLabel(attempt.provider)}: ${attempt.error || "failed"}`),
        );
      });
      card.append(list);
    }
    els.extractResult.append(card);
  }

  async function extractText(text) {
    if (state.busy) {
      showToast("Wait for the current chat answer to finish, or press Stop.");
      return;
    }
    const value = String(text || "").trim();
    if (!value) {
      showToast("Enter some text to extract.");
      els.extractInput.focus();
      return;
    }

    const started = performance.now();
    const previousLabel = els.extractBtn.textContent;
    els.extractBtn.disabled = true;
    els.extractBtn.textContent = "Extracting…";
    els.extractResult.classList.remove("is-empty");
    els.extractResult.replaceChildren();
    const loading = createEl("div", "thinking");
    const dots = createEl("span", "thinking-dots");
    dots.append(createEl("span"), createEl("span"), createEl("span"));
    loading.append(dots, createEl("span", "", "Reading the text and calling the fallback chain…"));
    els.extractResult.append(loading);
    resetPipeline();

    try {
      const response = await fetch(apiPath("/extract"), {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: value }),
      });

      if (!response.ok) {
        const error = await readError(response);
        renderExtractError(error.message, error.attempts);
        markPipeline(error.attempts || [], null);
        showToast(error.message);
        return;
      }

      const data = await response.json();
      const provider = response.headers.get("X-Provider");
      const cached = response.headers.get("X-Cache") === "HIT";
      const latencyHeader = Number(response.headers.get("X-Latency-Ms"));
      const latencyMs = Number.isFinite(latencyHeader)
        ? latencyHeader
        : Math.round(performance.now() - started);

      renderExtractResult(data, { provider, cached, latencyMs });
      const attempts = [];
      markPipeline(attempts, provider, { cached, final: true });
    } catch (error) {
      renderExtractError(error.message || "The extraction request failed.");
      showToast(error.message || "The extraction request failed.");
    } finally {
      els.extractBtn.disabled = false;
      els.extractBtn.textContent = previousLabel || "Extract";
      scheduleHealthRefresh();
    }
  }

  /* ------------------------------------------------------------------ */
  /* Tabs, clear, copy                                                  */
  /* ------------------------------------------------------------------ */

  function setTab(name) {
    state.tab = name;
    els.tabs.forEach((tab) => {
      const active = tab.dataset.tab === name;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    els.chatView.classList.toggle("is-active", name === "chat");
    els.answerView.classList.toggle("is-active", name === "answer");
    els.extractView.classList.toggle("is-active", name === "extract");
    els.chatView.hidden = name !== "chat";
    els.answerView.hidden = name !== "answer";
    els.extractView.hidden = name !== "extract";
    if (name === "chat") {
      window.setTimeout(() => els.messageInput.focus(), 40);
    } else if (name === "answer") {
      window.setTimeout(() => els.answerInput.focus(), 40);
    } else {
      window.setTimeout(() => els.extractInput.focus(), 40);
    }
  }

  function resetChat() {
    state.chatSeq += 1;
    if (state.chatAbort) state.chatAbort.abort();
    state.chatAbort = null;
    setBusy(false);
    $$(".message", els.messages).forEach((node) => node.remove());
    els.welcome.hidden = false;
    resetPipeline();
    scrollToBottom(true);
  }

  function resetAnswer() {
    state.answerSeq += 1;
    state.answerHistory = [];
    setAnswerBusy(false);
    $$(".message", els.answerMessages).forEach((node) => node.remove());
    els.answerWelcome.hidden = false;
    resetPipeline();
    scrollToBottom(true, els.answerMessages, true);
  }

  function resetExtract() {
    els.extractResult.classList.add("is-empty");
    els.extractResult.replaceChildren();
    const empty = createEl("div", "result-empty");
    empty.append(
      createEl("span", "result-icon", "{ }"),
      createEl("p", "", "Your extracted fields will appear here."),
    );
    els.extractResult.append(empty);
  }

  function clearCurrentView() {
    if (state.tab === "chat") {
      resetChat();
      showToast("Chat cleared.");
    } else if (state.tab === "answer") {
      resetAnswer();
      showToast("Syllabus Q&A cleared.");
    } else {
      resetExtract();
      showToast("Extraction result cleared.");
    }
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch {
      // Fall through to the legacy copy path.
    }

    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.append(area);
    area.select();
    let copied = false;
    try {
      copied = document.execCommand("copy");
    } catch {
      copied = false;
    }
    area.remove();
    return copied;
  }

  function resizeComposer(input = els.messageInput) {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
  }

  /* ------------------------------------------------------------------ */
  /* Event wiring                                                       */
  /* ------------------------------------------------------------------ */

  els.messages.addEventListener(
    "scroll",
    () => {
      const box = els.messages;
      state.scrollPinned = box.scrollHeight - box.scrollTop - box.clientHeight < 140;
    },
    { passive: true },
  );

  els.answerMessages.addEventListener(
    "scroll",
    () => {
      const box = els.answerMessages;
      state.answerScrollPinned = box.scrollHeight - box.scrollTop - box.clientHeight < 140;
    },
    { passive: true },
  );

  els.tabs.forEach((tab) => {
    tab.addEventListener("click", () => setTab(tab.dataset.tab));
  });

  els.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendChatMessage(els.messageInput.value);
  });

  els.answerForm.addEventListener("submit", (event) => {
    event.preventDefault();
    askDocument(els.answerInput.value);
  });

  els.messageInput.addEventListener("input", () => resizeComposer(els.messageInput));
  els.messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  els.answerInput.addEventListener("input", () => resizeComposer(els.answerInput));
  els.answerInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      els.answerForm.requestSubmit();
    }
  });

  els.stopBtn.addEventListener("click", () => {
    if (state.chatAbort) state.chatAbort.abort();
  });

  els.clearBtn.addEventListener("click", clearCurrentView);

  $$("#welcome .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const prompt = chip.dataset.prompt || chip.textContent;
      els.messageInput.value = prompt.trim();
      resizeComposer(els.messageInput);
      els.chatForm.requestSubmit();
    });
  });

  $$(".answer-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const question = chip.dataset.question || chip.textContent;
      els.answerInput.value = question.trim();
      resizeComposer(els.answerInput);
      els.answerForm.requestSubmit();
    });
  });

  els.extractForm.addEventListener("submit", (event) => {
    event.preventDefault();
    extractText(els.extractInput.value);
  });

  els.extractExample.addEventListener("click", () => {
    state.extractExampleIndex = (state.extractExampleIndex + 1) % EXTRACT_EXAMPLES.length;
    els.extractInput.value = EXTRACT_EXAMPLES[state.extractExampleIndex];
    els.extractInput.focus();
  });

  els.extractInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      els.extractForm.requestSubmit();
    }
  });

  els.copyCurl.addEventListener("click", async () => {
    const origin = API_BASE || window.location.origin;
    let command =
      `curl -N -X POST '${origin}/chat' ` +
      `-H 'Content-Type: application/json' ` +
      `-d '{"message":"Hello from curl"}'`;
    if (state.tab === "answer") {
      command =
        `curl -X POST '${origin}/answer' ` +
        `-H 'Content-Type: application/json' ` +
        `-d '{"question":"How many credits does Discrete Structures carry?","history":[]}'`;
    } else if (state.tab === "extract") {
      command =
        `curl -X POST '${origin}/extract' ` +
        `-H 'Content-Type: application/json' ` +
        `-d '{"text":"Rahul paid 500 rupees on 3 Dec"}'`;
    }
    const copied = await copyText(command);
    showToast(copied ? "curl command copied." : "Could not access the clipboard.");
  });

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && Date.now() - state.lastHealthAt > 60_000) {
      loadHealth();
    }
  });

  resizeComposer(els.messageInput);
  resizeComposer(els.answerInput);
  loadHealth({ initial: true });
})();
