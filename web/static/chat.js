/* PopIntel Gemini-Style Grounded Chat Workspace (localStorage threads, safe Markdown, evidence drawer) */
(function initPopIntelChat() {
  const STORAGE_KEY = 'popintel_chat_threads_v1';
  const MAX_HISTORY_TO_SEND = 10;

  const sidebar = document.getElementById('chat-sidebar');
  const sidebarToggleBtn = document.getElementById('sidebar-toggle-btn');
  const newChatBtn = document.getElementById('new-chat-btn');
  const threadListEl = document.getElementById('thread-list');
  const emptyStateEl = document.getElementById('chat-empty-state');
  const messagesEl = document.getElementById('chat-messages');
  const scrollAreaEl = document.getElementById('chat-scroll-area');
  const formEl = document.getElementById('chat-composer-form');
  const inputEl = document.getElementById('chat-input');
  const sendBtn = document.getElementById('chat-send-btn');

  let threads = [];
  let activeThreadId = null;
  let isSending = false;

  /* -------------------------------------------------------------------------
     XSS-Safe Markdown Renderer (HTML-escapes all text before formatting)
     ------------------------------------------------------------------------- */
  function escapeHtml(raw) {
    return String(raw ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatInline(escapedLine) {
    let out = escapedLine;
    out = out.replace(/`([^`]+)`/g, '<code>$1</code>');
    out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    out = out.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return out;
  }

  function renderSafeMarkdown(rawText) {
    const escaped = escapeHtml(rawText || '').replace(/\r\n/g, '\n');
    const lines = escaped.split('\n');
    const html = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i].trim();
      if (!line) {
        i++;
        continue;
      }

      // Headings (##, ###, ####)
      const hMatch = line.match(/^(#{2,4})\s+(.+)$/);
      if (hMatch) {
        const level = hMatch[1].length;
        html.push(`<h${level}>${formatInline(hMatch[2])}</h${level}>`);
        i++;
        continue;
      }

      // Blockquote
      if (line.startsWith('&gt; ')) {
        const quoteLines = [];
        while (i < lines.length && lines[i].trim().startsWith('&gt; ')) {
          quoteLines.push(formatInline(lines[i].trim().slice(5)));
          i++;
        }
        html.push(`<blockquote><p>${quoteLines.join('<br/>')}</p></blockquote>`);
        continue;
      }

      // GFM Table
      if (
        line.includes('|') &&
        i + 1 < lines.length &&
        /^\|?[\s:-]+\|[\s|:-]+$/.test(lines[i + 1].trim())
      ) {
        const parseRow = (rowStr) =>
          rowStr
            .replace(/^\|/, '')
            .replace(/\|$/, '')
            .split('|')
            .map((c) => formatInline(c.trim()));

        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes('|')) {
          rows.push(parseRow(lines[i].trim()));
          i++;
        }
        const thead = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead>`;
        const tbody = `<tbody>${rows
          .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`)
          .join('')}</tbody>`;
        html.push(`<div class="overflow-x-auto"><table>${thead}${tbody}</table></div>`);
        continue;
      }

      // Unordered list
      if (/^[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
          items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*•]\s+/, ''))}</li>`);
          i++;
        }
        html.push(`<ul>${items.join('')}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+\.\s+/, ''))}</li>`);
          i++;
        }
        html.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      // Paragraph
      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{2,4})\s+/.test(lines[i].trim()) &&
        !/^[-*•]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !lines[i].trim().startsWith('&gt; ')
      ) {
        paraLines.push(formatInline(lines[i].trim()));
        i++;
      }
      html.push(`<p>${paraLines.join('<br/>')}</p>`);
    }

    return html.join('\n');
  }

  /* -------------------------------------------------------------------------
     localStorage Thread Management
     ------------------------------------------------------------------------- */
  function loadThreads() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          threads = parsed;
        }
      }
    } catch (_err) {
      threads = [];
    }
  }

  function saveThreads() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
    } catch (_err) {
      // Ignore quota errors cleanly
    }
  }

  function createThread(initialTitle) {
    const id = `thr_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const thread = {
      id,
      title: initialTitle || 'New Conversation',
      updatedAt: Date.now(),
      messages: [],
    };
    threads.unshift(thread);
    activeThreadId = id;
    saveThreads();
    return thread;
  }

  function getActiveThread() {
    return threads.find((t) => t.id === activeThreadId) || null;
  }

  function deleteThread(id) {
    threads = threads.filter((t) => t.id !== id);
    if (activeThreadId === id) {
      activeThreadId = threads.length ? threads[0].id : null;
    }
    saveThreads();
    renderSidebar();
    renderConversation();
  }

  function renderSidebar() {
    if (!threadListEl) return;
    threadListEl.innerHTML = '';

    if (!threads.length) {
      const empty = document.createElement('p');
      empty.className = 'px-3 py-4 text-xs text-zinc-500';
      empty.textContent = 'No conversations yet. Ask a question to begin.';
      threadListEl.appendChild(empty);
      return;
    }

    threads.forEach((thr) => {
      const isActive = thr.id === activeThreadId;
      const row = document.createElement('div');
      row.className = `group flex items-center justify-between gap-1 rounded-xl px-2.5 py-2 text-xs transition-colors ${
        isActive
          ? 'border border-sky-400/30 bg-sky-500/15 text-white'
          : 'border border-transparent text-zinc-400 hover:bg-white/5 hover:text-zinc-200'
      }`;

      const selectBtn = document.createElement('button');
      selectBtn.type = 'button';
      selectBtn.className = 'flex-1 truncate text-left font-medium';
      selectBtn.textContent = thr.title;
      selectBtn.addEventListener('click', () => {
        activeThreadId = thr.id;
        renderSidebar();
        renderConversation();
        if (window.innerWidth < 1024 && sidebar) {
          sidebar.classList.add('is-collapsed');
        }
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.title = 'Delete conversation';
      delBtn.setAttribute('aria-label', 'Delete conversation');
      delBtn.className =
        'shrink-0 rounded-md p-1 text-zinc-500 opacity-0 transition-opacity hover:bg-white/10 hover:text-rose-400 group-hover:opacity-100 focus:opacity-100';
      delBtn.innerHTML =
        '<svg class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M6 7h12M9 7V5h6v2m-7 3v8m4-8v8m4-8v8M7 7l1 13h8l1-13" stroke-linecap="round" stroke-linejoin="round"/></svg>';
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteThread(thr.id);
      });

      row.appendChild(selectBtn);
      row.appendChild(delBtn);
      threadListEl.appendChild(row);
    });
  }

  /* -------------------------------------------------------------------------
     Collapsible "Verified Data & Sources" Drawer (Collapsed by Default)
     ------------------------------------------------------------------------- */
  function formatFigureValue(val) {
    if (val === null || val === undefined) return '—';
    const num = Number(val);
    if (Number.isNaN(num)) return String(val);
    if (Math.abs(num) >= 1e6) return num.toLocaleString(undefined, { maximumFractionDigits: 0 });
    return num.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }

  function buildEvidenceDrawer(meta) {
    const status = meta.audit_status || 'abstained';
    const figures = Array.isArray(meta.key_figures) ? meta.key_figures : [];
    const citations = Array.isArray(meta.methodology_citations) ? meta.methodology_citations : [];
    const traces = Array.isArray(meta.tool_traces) ? meta.tool_traces : [];
    const notes = Array.isArray(meta.audit_notes) ? meta.audit_notes : [];
    const assumptions = Array.isArray(meta.assumptions) ? meta.assumptions : [];
    const limitations = Array.isArray(meta.limitations) ? meta.limitations : [];
    const sources = Array.isArray(meta.provenance?.source_ids) ? meta.provenance.source_ids : [];

    const badgeConfig =
      status === 'verified'
        ? {
            label: 'Verified',
            dot: 'bg-emerald-400',
            pill: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/15',
          }
        : status === 'repaired_verified'
          ? {
              label: 'Repaired & Verified',
              dot: 'bg-amber-400',
              pill: 'border-amber-500/30 bg-amber-500/10 text-amber-300 hover:bg-amber-500/15',
            }
          : {
              label: 'Abstained',
              dot: 'bg-rose-400',
              pill: 'border-rose-500/30 bg-rose-500/10 text-rose-300 hover:bg-rose-500/15',
            };

    const sourceCount = Math.max(sources.length, citations.length);
    const wrap = document.createElement('div');
    wrap.className = 'mt-3.5';

    const toggleBtn = document.createElement('button');
    toggleBtn.type = 'button';
    toggleBtn.setAttribute('aria-expanded', 'false');
    toggleBtn.className = `inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium transition-colors ${badgeConfig.pill}`;
    toggleBtn.innerHTML = `
      <span class="h-1.5 w-1.5 rounded-full ${badgeConfig.dot}"></span>
      <span>${escapeHtml(badgeConfig.label)} • ${figures.length} figure${figures.length === 1 ? '' : 's'} • ${sourceCount} source${sourceCount === 1 ? '' : 's'}</span>
      <svg class="drawer-arrow h-3.5 w-3.5 transition-transform duration-200" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
        <path d="M6 9l6 6 6-6" stroke-linecap="round" stroke-linejoin="round"></path>
      </svg>
    `;

    const drawerBody = document.createElement('div');
    drawerBody.className = 'accordion-body mt-2.5';
    const inner = document.createElement('div');
    inner.className = 'accordion-inner';

    const card = document.createElement('div');
    card.className =
      'space-y-4 rounded-xl border border-white/10 bg-obsidian/90 p-4 text-xs text-zinc-300';

    // Provenance bar
    const provLine = document.createElement('div');
    provLine.className = 'flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-2.5 text-[11px] text-zinc-400';
    const provSources = sources.length ? sources.join(', ') : 'un_wpp_2024';
    const provModel = `${meta.provider_used || 'llm'} / ${meta.model_used || 'default'}`;
    provLine.innerHTML = `
      <span><strong class="text-zinc-200">Sources:</strong> ${escapeHtml(provSources)}</span>
      <span><strong class="text-zinc-200">Engine:</strong> ${escapeHtml(provModel)} (${escapeHtml(meta.output_mode_used || 'tool')})</span>
    `;
    card.appendChild(provLine);

    // Key Figures Table
    if (figures.length) {
      const figSection = document.createElement('div');
      figSection.innerHTML = `<p class="mb-2 text-[11px] font-semibold uppercase tracking-wider text-sky-400">Verified Key Figures (${figures.length})</p>`;
      const tblWrap = document.createElement('div');
      tblWrap.className = 'overflow-x-auto rounded-lg border border-white/10';
      const rowsHtml = figures
        .map((f) => {
          const ref = f.evidence_ref
            ? `${f.evidence_ref.tool_trace_id}:${f.evidence_ref.json_path}`
            : '';
          return `<tr class="border-t border-white/5">
            <td class="px-2.5 py-1.5 text-zinc-200">${escapeHtml(f.label)}</td>
            <td class="px-2.5 py-1.5 font-mono text-white">${escapeHtml(formatFigureValue(f.value))}</td>
            <td class="px-2.5 py-1.5 text-zinc-400">${escapeHtml(f.unit)}</td>
            <td class="px-2.5 py-1.5 text-zinc-300">${escapeHtml(f.country_iso3 || 'Global')}</td>
            <td class="px-2.5 py-1.5 text-zinc-300">${escapeHtml(f.year_or_range)}</td>
            <td class="px-2.5 py-1.5 text-zinc-400">${escapeHtml(f.observation_type)}</td>
            <td class="px-2.5 py-1.5 font-mono text-[10px] text-sky-300/80">${escapeHtml(ref)}</td>
          </tr>`;
        })
        .join('');
      tblWrap.innerHTML = `
        <table class="w-full text-left text-[11px]">
          <thead class="bg-white/5 text-zinc-400">
            <tr>
              <th class="px-2.5 py-1.5">Metric</th>
              <th class="px-2.5 py-1.5">Value</th>
              <th class="px-2.5 py-1.5">Unit</th>
              <th class="px-2.5 py-1.5">ISO3</th>
              <th class="px-2.5 py-1.5">Year</th>
              <th class="px-2.5 py-1.5">Type</th>
              <th class="px-2.5 py-1.5">Evidence Ref</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      `;
      figSection.appendChild(tblWrap);
      card.appendChild(figSection);
    }

    // Methodology Citations
    if (citations.length) {
      const citSection = document.createElement('div');
      citSection.innerHTML = `<p class="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-sky-400">Methodology Citations (${citations.length})</p>`;
      const ul = document.createElement('ul');
      ul.className = 'space-y-1.5 text-zinc-400';
      citations.forEach((c) => {
        const li = document.createElement('li');
        const pageTxt = c.page_number != null ? ` (p. ${c.page_number})` : '';
        li.innerHTML = `<strong class="text-zinc-200">${escapeHtml(c.title || c.doc_id)}${escapeHtml(pageTxt)}:</strong> ${escapeHtml(c.excerpt || '')}`;
        ul.appendChild(li);
      });
      citSection.appendChild(ul);
      card.appendChild(citSection);
    }

    // Tool Traces
    if (traces.length) {
      const trSection = document.createElement('div');
      trSection.innerHTML = `<p class="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Tool Execution Trace (${traces.length})</p>`;
      const ul = document.createElement('ul');
      ul.className = 'space-y-1 font-mono text-[11px] text-zinc-400';
      traces.forEach((t) => {
        const li = document.createElement('li');
        const argsStr = JSON.stringify(t.arguments || {});
        li.textContent = `${t.tool_trace_id} • ${t.tool_name}(${argsStr}) -> ${t.status}`;
        ul.appendChild(li);
      });
      trSection.appendChild(ul);
      card.appendChild(trSection);
    }

    // Assumptions / Limitations / Audit Notes
    const extras = [
      ...assumptions.map((a) => `Assumption: ${a}`),
      ...limitations.map((l) => `Limitation: ${l}`),
      ...(status !== 'verified' ? notes.map((n) => `Audit: ${n}`) : []),
    ];
    if (extras.length) {
      const exSection = document.createElement('div');
      exSection.innerHTML = `<p class="mb-1 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Epistemic &amp; Audit Notes</p>`;
      const ul = document.createElement('ul');
      ul.className = 'list-disc space-y-1 pl-4 text-[11px] text-zinc-400';
      extras.forEach((item) => {
        const li = document.createElement('li');
        li.textContent = item;
        ul.appendChild(li);
      });
      exSection.appendChild(ul);
      card.appendChild(exSection);
    }

    inner.appendChild(card);
    drawerBody.appendChild(inner);
    wrap.appendChild(toggleBtn);
    wrap.appendChild(drawerBody);

    toggleBtn.addEventListener('click', () => {
      const isOpen = drawerBody.classList.contains('is-open');
      drawerBody.classList.toggle('is-open', !isOpen);
      toggleBtn.setAttribute('aria-expanded', String(!isOpen));
      const arrow = toggleBtn.querySelector('.drawer-arrow');
      if (arrow) {
        arrow.style.transform = !isOpen ? 'rotate(180deg)' : 'rotate(0deg)';
      }
    });

    return wrap;
  }

  /* -------------------------------------------------------------------------
     Render Conversation Stream & Animated Progress Stepper
     ------------------------------------------------------------------------- */
  function createMessageNode(msg) {
    const wrapper = document.createElement('article');
    wrapper.className = 'msg-enter';

    if (msg.role === 'user') {
      wrapper.classList.add('flex', 'justify-end');
      const bubble = document.createElement('div');
      bubble.className =
        'max-w-[85%] rounded-2xl rounded-br-md border border-white/10 bg-charcoal px-4 py-3 text-sm leading-relaxed text-white shadow-md sm:max-w-[75%]';
      bubble.textContent = msg.content;
      wrapper.appendChild(bubble);
      return wrapper;
    }

    // Assistant message
    wrapper.classList.add('flex', 'items-start', 'gap-3');
    const avatar = document.createElement('div');
    avatar.className =
      'mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-sky-400/30 bg-sky-500/15 text-sky-400';
    avatar.innerHTML =
      '<svg class="h-4 w-4" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.2" viewBox="0 0 24 24"><path d="M3 3v18h18"></path><path d="M7 16l4-4 4 4 5-6"></path></svg>';

    const bodyCol = document.createElement('div');
    bodyCol.className = 'min-w-0 flex-1';

    if (msg.error) {
      const errBox = document.createElement('div');
      errBox.className =
        'rounded-2xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200';
      errBox.textContent = msg.content;
      bodyCol.appendChild(errBox);
    } else {
      const prose = document.createElement('div');
      prose.className =
        'md-prose rounded-2xl border border-white/10 bg-charcoal/85 px-5 py-4 shadow-lg backdrop-blur-sm';
      prose.innerHTML = renderSafeMarkdown(msg.content);
      bodyCol.appendChild(prose);

      if (msg.meta) {
        bodyCol.appendChild(buildEvidenceDrawer(msg.meta));
      }
    }

    wrapper.appendChild(avatar);
    wrapper.appendChild(bodyCol);
    return wrapper;
  }

  function createProgressStepper() {
    const steps = [
      'Querying UN/WB data',
      'Analyzing demographic drivers',
      'Auditing numeric claims',
    ];
    const node = document.createElement('div');
    node.className = 'msg-enter flex items-start gap-3';
    node.id = 'active-progress-stepper';

    node.innerHTML = `
      <div class="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-sky-400/30 bg-sky-500/15 text-sky-400">
        <span class="h-2.5 w-2.5 animate-pulse rounded-full bg-sky-400"></span>
      </div>
      <div class="stepper-shimmer flex-1 rounded-2xl border border-sky-400/20 bg-charcoal/90 px-4 py-3.5">
        <div class="flex flex-wrap items-center gap-3 text-xs">
          ${steps
            .map(
              (label, idx) => `
            <span class="stepper-step flex items-center gap-1.5 font-medium ${
              idx === 0 ? 'text-sky-300' : 'text-zinc-500'
            }" data-step-idx="${idx}">
              <span class="h-1.5 w-1.5 rounded-full ${
                idx === 0 ? 'bg-sky-400 animate-pulse' : 'bg-zinc-600'
              }"></span>
              <span>${label}</span>
            </span>
          `
            )
            .join('<span class="text-zinc-600">→</span>')}
        </div>
      </div>
    `;

    let activeIdx = 0;
    const timer = setInterval(() => {
      activeIdx = Math.min(steps.length - 1, activeIdx + 1);
      node.querySelectorAll('.stepper-step').forEach((el) => {
        const idx = parseInt(el.dataset.stepIdx || '0', 10);
        const dot = el.querySelector('span');
        if (idx < activeIdx) {
          el.className = 'stepper-step flex items-center gap-1.5 font-medium text-emerald-400';
          if (dot) dot.className = 'h-1.5 w-1.5 rounded-full bg-emerald-400';
        } else if (idx === activeIdx) {
          el.className = 'stepper-step flex items-center gap-1.5 font-medium text-sky-300';
          if (dot) dot.className = 'h-1.5 w-1.5 rounded-full bg-sky-400 animate-pulse';
        } else {
          el.className = 'stepper-step flex items-center gap-1.5 font-medium text-zinc-500';
          if (dot) dot.className = 'h-1.5 w-1.5 rounded-full bg-zinc-600';
        }
      });
    }, 2200);

    return {
      node,
      stop() {
        clearInterval(timer);
        if (node.parentNode) node.parentNode.removeChild(node);
      },
    };
  }

  function scrollToBottom() {
    if (!scrollAreaEl) return;
    scrollAreaEl.scrollTo({ top: scrollAreaEl.scrollHeight, behavior: 'smooth' });
  }

  function renderConversation() {
    const thread = getActiveThread();
    const hasMessages = Boolean(thread && thread.messages.length);

    if (emptyStateEl) emptyStateEl.classList.toggle('hidden', hasMessages);
    if (messagesEl) {
      messagesEl.classList.toggle('hidden', !hasMessages);
      messagesEl.innerHTML = '';
      if (hasMessages) {
        thread.messages.forEach((m) => messagesEl.appendChild(createMessageNode(m)));
        scrollToBottom();
      }
    }
  }

  /* -------------------------------------------------------------------------
     Submit Question -> POST /v1/ask (with multi-turn history)
     ------------------------------------------------------------------------- */
  async function submitQuestion(rawQuestion) {
    const question = String(rawQuestion || '').trim();
    if (!question || isSending) return;
    if (question.length < 3) return;

    let thread = getActiveThread();
    if (!thread) {
      thread = createThread(question.slice(0, 52));
    } else if (thread.messages.length === 0) {
      thread.title = question.slice(0, 52);
    }

    // Build capped prior conversation history BEFORE appending the current user question
    const historyPayload = thread.messages
      .filter((m) => !m.error && (m.role === 'user' || m.role === 'assistant'))
      .slice(-MAX_HISTORY_TO_SEND)
      .map((m) => ({
        role: m.role,
        content: String(m.content || '').slice(0, 1800),
      }));

    thread.messages.push({ role: 'user', content: question });
    thread.updatedAt = Date.now();
    saveThreads();

    isSending = true;
    if (sendBtn) sendBtn.disabled = true;
    if (inputEl) {
      inputEl.value = '';
      inputEl.style.height = 'auto';
    }

    renderSidebar();
    renderConversation();

    const stepper = createProgressStepper();
    if (messagesEl) {
      messagesEl.appendChild(stepper.node);
      scrollToBottom();
    }

    try {
      const resp = await fetch('/v1/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          include_tool_trace: true,
          history: historyPayload,
        }),
      });

      const body = await resp.json().catch(() => ({}));
      stepper.stop();

      if (!resp.ok) {
        const errMsg =
          body?.error?.message ||
          body?.detail ||
          `Request failed with HTTP ${resp.status}. Ensure GEMINI_API_KEY or Ollama is configured in .env.`;
        thread.messages.push({ role: 'assistant', content: errMsg, error: true });
      } else {
        const data = body.data || {};
        thread.messages.push({
          role: 'assistant',
          content: data.direct_answer || 'No answer returned.',
          meta: {
            audit_status: data.audit_status,
            key_figures: data.key_figures || [],
            methodology_citations: data.methodology_citations || [],
            assumptions: data.assumptions || [],
            limitations: data.limitations || [],
            audit_notes: data.audit_notes || [],
            tool_traces: data.tool_traces || [],
            provider_used: data.provider_used,
            model_used: data.model_used,
            output_mode_used: data.output_mode_used,
            provenance: body.provenance || {},
          },
        });
      }
    } catch (err) {
      stepper.stop();
      thread.messages.push({
        role: 'assistant',
        content: `Could not reach PopIntel API (/v1/ask): ${err?.message || 'network error'}`,
        error: true,
      });
    } finally {
      isSending = false;
      if (sendBtn) sendBtn.disabled = false;
      thread.updatedAt = Date.now();
      saveThreads();
      renderSidebar();
      renderConversation();
      if (inputEl) inputEl.focus();
    }
  }

  /* -------------------------------------------------------------------------
     Wire UI Events & Auto-Submit /chat?q=...
     ------------------------------------------------------------------------- */
  async function hydrateHealthPill() {
    const pill = document.getElementById('chat-health-pill');
    if (!pill) return;
    try {
      const resp = await fetch('/health');
      if (!resp.ok) return;
      const h = await resp.json();
      pill.innerHTML = `<span class="h-2 w-2 rounded-full bg-emerald-400"></span><span>${h.countries_count || 237} locations • Schema ${escapeHtml(h.schema_version || '1.3')}</span>`;
    } catch (_err) {
      // Keep default label
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    loadThreads();
    if (window.innerWidth < 1024 && sidebar) {
      sidebar.classList.add('is-collapsed');
    }

    if (sidebarToggleBtn && sidebar) {
      sidebarToggleBtn.addEventListener('click', () => {
        sidebar.classList.toggle('is-collapsed');
      });
    }

    if (newChatBtn) {
      newChatBtn.addEventListener('click', () => {
        activeThreadId = null;
        renderSidebar();
        renderConversation();
        if (inputEl) inputEl.focus();
      });
    }

    document.querySelectorAll('.starter-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const prompt = chip.getAttribute('data-prompt') || '';
        if (prompt) submitQuestion(prompt);
      });
    });

    if (inputEl) {
      inputEl.addEventListener('input', () => {
        inputEl.style.height = 'auto';
        inputEl.style.height = `${Math.min(160, inputEl.scrollHeight)}px`;
      });
      inputEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          submitQuestion(inputEl.value);
        }
      });
    }

    if (formEl && inputEl) {
      formEl.addEventListener('submit', (e) => {
        e.preventDefault();
        submitQuestion(inputEl.value);
      });
    }

    hydrateHealthPill();

    // Handle /chat?q=<encoded_prompt> auto-submit cleanly
    const params = new URLSearchParams(window.location.search);
    const initialQuery = (params.get('q') || '').trim();
    if (initialQuery) {
      activeThreadId = null;
      window.history.replaceState({}, document.title, '/chat');
      renderSidebar();
      renderConversation();
      submitQuestion(initialQuery);
    } else {
      if (threads.length) activeThreadId = threads[0].id;
      renderSidebar();
      renderConversation();
    }
  });
})();
