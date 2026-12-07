/* ==========================================================================
   海光模型量化笔记 — 极简文档交互：主题同步、动态目录、检索、矩阵筛选与代码复制
   ========================================================================== */

(function () {
  'use strict';

  const docEl = document.documentElement;

  /* 1. 主题切换 & 与内嵌架构图同步 */
  const themeBtn = document.getElementById('theme-toggle');
  const diagramIframe = document.getElementById('model-diagram');

  function currentTheme() {
    return docEl.dataset.theme === 'dark' ? 'dark' : 'light';
  }

  function syncIframeTheme() {
    if (!diagramIframe) return;
    const t = currentTheme();
    try {
      const idoc = diagramIframe.contentDocument;
      if (idoc && idoc.documentElement) {
        if (t === 'dark') idoc.documentElement.dataset.theme = 'dark';
        else delete idoc.documentElement.dataset.theme;
      }
    } catch (_) {}
    try {
      if (diagramIframe.contentWindow) {
        diagramIframe.contentWindow.postMessage({ type: 'theme-change', theme: t }, location.origin);
      }
    } catch (_) {}
  }

  function applyTheme(theme) {
    if (theme === 'dark') docEl.dataset.theme = 'dark';
    else delete docEl.dataset.theme;
    try { localStorage.setItem('hqn-theme', theme); } catch (_) {}
    syncIframeTheme();
  }

  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark');
    });
  }

  if (diagramIframe) {
    diagramIframe.addEventListener('load', syncIframeTheme);
    syncIframeTheme();

    window.addEventListener('message', event => {
      if (event.origin !== location.origin || event.source !== diagramIframe.contentWindow) return;
      const h = event.data && event.data.height;
      if (event.data && event.data.type === 'diagram-size' && Number.isInteger(h) && h > 0) {
        diagramIframe.style.height = h + 'px';
      }
    });

    for (const link of document.querySelectorAll('[data-diagram-model]')) {
      link.addEventListener('click', event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        const target = new URL(link.href, location.href);
        target.searchParams.set('embed', '1');
        target.searchParams.set('theme', currentTheme());
        diagramIframe.src = target.pathname + target.search;
        const archSection = document.getElementById('architecture');
        if (archSection) archSection.scrollIntoView({ behavior: 'smooth' });
      });
    }
  }

  /* 2. 表格横向滚动容器包装 */
  for (const table of document.querySelectorAll('article table')) {
    if (table.closest('.table-scroll')) continue;
    const scroller = document.createElement('div');
    scroller.className = 'table-scroll';
    scroller.tabIndex = 0;
    scroller.setAttribute('role', 'region');
    scroller.setAttribute('aria-label', '可横向滚动的数据表格');
    table.replaceWith(scroller);
    scroller.append(table);
  }

  /* 3. 单遍词法代码着色 + 一键复制 */
  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function highlightCode(raw, lang) {
    if (lang === 'bash' || lang === 'sh' || lang === 'shell') {
      const re = /(#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|((?:^|[\s=])--?[a-zA-Z0-9][a-zA-Z0-9_-]*)|\b(python3?|torchrun|pip|git|cd|export|HIP_VISIBLE_DEVICES|SGLANG_DISABLE_DSA_INDEXER_FUSION)\b/g;
      let out = '', last = 0, m;
      while ((m = re.exec(raw)) !== null) {
        out += escapeHtml(raw.slice(last, m.index));
        if (m[1]) out += '<span class="tok-cmt">' + escapeHtml(m[1]) + '</span>';
        else if (m[2]) out += '<span class="tok-str">' + escapeHtml(m[2]) + '</span>';
        else if (m[3]) {
          const lead = m[3][0] === '-' ? '' : m[3][0];
          const flag = m[3][0] === '-' ? m[3] : m[3].slice(1);
          out += escapeHtml(lead) + '<span class="tok-flag">' + escapeHtml(flag) + '</span>';
        } else if (m[4]) out += '<span class="tok-kw">' + escapeHtml(m[4]) + '</span>';
        last = re.lastIndex;
      }
      return out + escapeHtml(raw.slice(last));
    }
    if (lang === 'python' || lang === 'py') {
      const re = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(import|from|def|class|return|for|in|if|elif|else|with|as|raise|try|except|and|or|not|break|continue|True|False|None)\b|\b(\d+(?:\.\d+)?)\b/g;
      let out = '', last = 0, m;
      while ((m = re.exec(raw)) !== null) {
        out += escapeHtml(raw.slice(last, m.index));
        if (m[1]) out += '<span class="tok-cmt">' + escapeHtml(m[1]) + '</span>';
        else if (m[2]) out += '<span class="tok-str">' + escapeHtml(m[2]) + '</span>';
        else if (m[3]) out += '<span class="tok-kw">' + escapeHtml(m[3]) + '</span>';
        else if (m[4]) out += '<span class="tok-num">' + escapeHtml(m[4]) + '</span>';
        last = re.lastIndex;
      }
      return out + escapeHtml(raw.slice(last));
    }
    if (lang === 'yaml' || lang === 'yml') {
      const re = /(#[^\n]*)|("(?:\\.|[^"\\\n])*")|(^[\t ]*[a-zA-Z0-9_.*"-]+)(?=:)/gm;
      let out = '', last = 0, m;
      while ((m = re.exec(raw)) !== null) {
        out += escapeHtml(raw.slice(last, m.index));
        if (m[1]) out += '<span class="tok-cmt">' + escapeHtml(m[1]) + '</span>';
        else if (m[2]) out += '<span class="tok-str">' + escapeHtml(m[2]) + '</span>';
        else if (m[3]) out += '<span class="tok-kw">' + escapeHtml(m[3]) + '</span>';
        last = re.lastIndex;
      }
      return out + escapeHtml(raw.slice(last));
    }
    return escapeHtml(raw);
  }

  for (const pre of document.querySelectorAll('article pre')) {
    if (pre.closest('.code-block')) continue;
    const code = pre.querySelector('code');
    if (!code) continue;
    const cls = (code.className || '') + ' ' + (pre.parentElement?.className || '');
    const match = cls.match(/language-([a-z0-9]+)/i);
    const lang = match ? match[1].toLowerCase() : 'text';
    const rawText = code.textContent || '';

    const wrap = document.createElement('div');
    wrap.className = 'code-block';

    const bar = document.createElement('div');
    bar.className = 'code-bar';

    const label = document.createElement('span');
    label.textContent = lang;

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'code-copy';
    copyBtn.textContent = '复制';
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(rawText.trim());
        copyBtn.textContent = '已复制';
        copyBtn.classList.add('is-copied');
        setTimeout(() => {
          copyBtn.textContent = '复制';
          copyBtn.classList.remove('is-copied');
        }, 1500);
      } catch (_) {
        copyBtn.textContent = '复制失败';
      }
    });

    bar.append(label, copyBtn);
    pre.replaceWith(wrap);
    wrap.append(bar, pre);

    if (lang !== 'text') code.innerHTML = highlightCode(rawText, lang);
  }

  /* 4. 动态多级目录、单激活 Scrollspy 与移动端抽屉 */
  const article = document.getElementById('article-body');
  const tocNav = document.getElementById('toc-nav');
  const progressBar = document.getElementById('reading-progress');
  const backTop = document.getElementById('back-top');

  const sidebar = document.getElementById('sidebar-drawer');
  const backdrop = document.getElementById('sidebar-backdrop');
  const tocToggle = document.getElementById('toc-toggle');
  const tocClose = document.getElementById('toc-close');

  function setDrawer(open) {
    if (!sidebar) return;
    sidebar.classList.toggle('is-open', open);
    if (backdrop) backdrop.hidden = !open;
    if (tocToggle) tocToggle.setAttribute('aria-expanded', String(open));
  }

  if (tocToggle) tocToggle.addEventListener('click', () => setDrawer(!sidebar.classList.contains('is-open')));
  if (tocClose) tocClose.addEventListener('click', () => setDrawer(false));
  if (backdrop) backdrop.addEventListener('click', () => setDrawer(false));

  const trackedHeadings = [];
  const linkById = new Map();
  const groupById = new Map();

  function resolveHeadingId(h) {
    const prev = h.previousElementSibling;
    const anchor = prev && (prev.classList.contains('section-anchor') ? prev : prev.querySelector('.section-anchor'));
    return (anchor && anchor.id) || h.id || '';
  }

  function extractIndexText(root) {
    if (!root) return '';
    if (root.nodeType === Node.TEXT_NODE) return root.nodeValue || '';
    if (root.nodeType !== Node.ELEMENT_NODE) return '';
    const tag = root.tagName.toUpperCase();
    if (tag === 'STYLE' || tag === 'SCRIPT') return '';
    let out = '';
    for (const child of root.childNodes) out += ' ' + extractIndexText(child);
    return out;
  }

  if (article && tocNav) {
    const headings = [...article.querySelectorAll('h2, h3')];
    const usedIds = new Set();
    const list = document.createElement('ol');
    list.className = 'toc-list';

    let currentGroup = null;
    let currentSub = null;

    headings.forEach((h, idx) => {
      let id = resolveHeadingId(h);
      if (!id) {
        let base = 'sec-' + (idx + 1);
        id = base;
        let n = 2;
        while (usedIds.has(id) || document.getElementById(id)) id = base + '-' + n++;
        h.id = id;
      }
      usedIds.add(id);

      const titleText = h.textContent.trim();
      trackedHeadings.push({ id, el: h });

      if (h.tagName === 'H2') {
        const li = document.createElement('li');
        li.className = 'toc-item';

        const row = document.createElement('div');
        row.className = 'toc-h2-row';

        const chev = document.createElement('button');
        chev.type = 'button';
        chev.className = 'toc-chevron';
        chev.setAttribute('aria-label', '展开或收起子节');
        chev.innerHTML = '<svg width="11" height="11" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 2.5 8 6l-3.5 3.5"/></svg>';
        chev.addEventListener('click', () => {
          li.dataset.manual = '1';
          li.classList.toggle('is-open');
        });

        const a = document.createElement('a');
        a.href = '#' + id;
        a.textContent = titleText;
        a.addEventListener('click', () => setDrawer(false));

        row.append(chev, a);
        li.append(row);

        const sub = document.createElement('ul');
        sub.className = 'toc-sublist';
        li.append(sub);
        list.append(li);

        currentGroup = li;
        currentSub = sub;
        linkById.set(id, a);
        groupById.set(id, li);
      } else if (h.tagName === 'H3' && currentSub) {
        const subLi = document.createElement('li');
        const a = document.createElement('a');
        a.href = '#' + id;
        a.textContent = titleText;
        a.addEventListener('click', () => setDrawer(false));
        subLi.append(a);
        currentSub.append(subLi);
        linkById.set(id, a);
        groupById.set(id, currentGroup);
      }
    });

    for (const item of list.querySelectorAll('.toc-item')) {
      const sub = item.querySelector('.toc-sublist');
      if (sub && sub.children.length === 0) {
        sub.remove();
        const chev = item.querySelector('.toc-chevron');
        if (chev) chev.style.visibility = 'hidden';
      }
    }

    tocNav.replaceChildren(list);
  }

  let rafScroll = false;
  function onScroll() {
    if (rafScroll) return;
    rafScroll = true;
    requestAnimationFrame(() => {
      rafScroll = false;
      const scrollTop = window.scrollY || docEl.scrollTop;
      const maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
      const pct = Math.min(100, Math.max(0, Math.round((scrollTop / maxScroll) * 100)));
      if (progressBar) progressBar.style.width = pct + '%';
      if (backTop) backTop.classList.toggle('is-visible', scrollTop > 420);

      if (!trackedHeadings.length) return;
      let active = trackedHeadings[0];
      for (const h of trackedHeadings) {
        if (h.el.getBoundingClientRect().top <= 115) active = h;
        else break;
      }
      for (const a of linkById.values()) a.removeAttribute('aria-current');
      const activeLink = linkById.get(active.id);
      if (activeLink) {
        activeLink.setAttribute('aria-current', 'location');
        const activeGrp = groupById.get(active.id);
        for (const item of tocNav.querySelectorAll('.toc-item')) {
          if (item === activeGrp) item.classList.add('is-open');
          else if (!item.dataset.manual) item.classList.remove('is-open');
        }
      }
    });
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  if (backTop) {
    backTop.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
  }

  /* 5. 站内即时搜索 (Ctrl+K) */
  const searchModal = document.getElementById('search-modal');
  const searchOpen = document.getElementById('search-open');
  const searchClose = document.getElementById('search-close');
  const searchBackdrop = document.getElementById('search-backdrop');
  const searchInput = document.getElementById('search-input');
  const searchResults = document.getElementById('search-results');

  const searchIndex = [];
  if (article) {
    [...article.querySelectorAll('h2, h3, h4')].forEach((h, i) => {
      let id = resolveHeadingId(h);
      if (!id) { id = 'heading-' + i; h.id = id; }
      let text = '';
      let cur = h.nextElementSibling;
      let guard = 0;
      while (cur && !/^H[234]$/.test(cur.tagName) && guard < 10) {
        text += ' ' + extractIndexText(cur);
        cur = cur.nextElementSibling;
        guard++;
      }
      searchIndex.push({ id, title: h.textContent.trim(), tag: h.tagName, body: text.replace(/\s+/g, ' ').trim() });
    });
  }

  let activeHitIdx = 0;

  function openSearch() {
    if (!searchModal) return;
    searchModal.hidden = false;
    searchInput.value = '';
    renderSearch('');
    setTimeout(() => searchInput.focus(), 10);
  }
  function closeSearch() {
    if (searchModal) searchModal.hidden = true;
  }

  function highlightMatch(str, q) {
    if (!q) return escapeHtml(str);
    const re = new RegExp('(' + q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'gi');
    return escapeHtml(str).replace(re, '<mark>$1</mark>');
  }

  function renderSearch(query) {
    if (!searchResults) return;
    const q = query.trim();
    const ql = q.toLowerCase();
    const hits = q
      ? searchIndex
          .map(item => {
            const tm = item.title.toLowerCase().indexOf(ql);
            const bm = item.body.toLowerCase().indexOf(ql);
            if (tm === -1 && bm === -1) return null;
            let snippet = item.body.slice(0, 110);
            if (bm > 28) snippet = '…' + item.body.slice(Math.max(0, bm - 28), bm + 84) + '…';
            return { ...item, score: (tm !== -1 ? 10 : 0) + (bm !== -1 ? 2 : 0), snippet };
          })
          .filter(Boolean)
          .sort((a, b) => b.score - a.score)
          .slice(0, 12)
      : searchIndex.filter(x => x.tag === 'H2' || x.tag === 'H3').slice(0, 10).map(x => ({
          ...x,
          snippet: x.body.slice(0, 88) + (x.body.length > 88 ? '…' : '')
        }));

    activeHitIdx = 0;
    if (!hits.length) {
      searchResults.innerHTML = '<div class="search-empty">未找到匹配内容，可尝试搜索 GLM-5.3、DeepSeek、MXFP4、SlimQuant 或 wo_a</div>';
      return;
    }

    searchResults.replaceChildren(...hits.map((hit, idx) => {
      const a = document.createElement('a');
      a.className = 'search-hit' + (idx === 0 ? ' is-active' : '');
      a.href = '#' + hit.id;
      a.setAttribute('role', 'option');
      a.innerHTML =
        '<div class="search-hit-title"><span>' + highlightMatch(hit.title, q) + '</span>' +
        '<span class="search-hit-badge">' + hit.tag + '</span></div>' +
        (hit.snippet ? '<div class="search-hit-snippet">' + highlightMatch(hit.snippet, q) + '</div>' : '');
      a.addEventListener('click', closeSearch);
      return a;
    }));
  }

  if (searchOpen) searchOpen.addEventListener('click', openSearch);
  if (searchClose) searchClose.addEventListener('click', closeSearch);
  if (searchBackdrop) searchBackdrop.addEventListener('click', closeSearch);
  if (searchInput) {
    searchInput.addEventListener('input', () => renderSearch(searchInput.value));
    searchInput.addEventListener('keydown', e => {
      const items = [...searchResults.querySelectorAll('.search-hit')];
      if (!items.length) return;
      if (e.key === 'ArrowDown') { e.preventDefault(); activeHitIdx = (activeHitIdx + 1) % items.length; }
      else if (e.key === 'ArrowUp') { e.preventDefault(); activeHitIdx = (activeHitIdx - 1 + items.length) % items.length; }
      else if (e.key === 'Enter') { e.preventDefault(); items[activeHitIdx].click(); return; }
      else return;
      items.forEach((el, i) => el.classList.toggle('is-active', i === activeHitIdx));
      items[activeHitIdx].scrollIntoView({ block: 'nearest' });
    });
  }

  window.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (searchModal && searchModal.hidden) openSearch();
      else closeSearch();
    } else if (e.key === 'Escape') {
      closeSearch();
      setDrawer(false);
    }
  });

  /* 6. 第 3 章模型横向矩阵筛选 */
  const matrixCtrl = document.getElementById('model-matrix-controls');
  const matrixTable = document.getElementById('model-matrix-table');
  const matrixCount = document.getElementById('model-matrix-count');
  if (matrixCtrl && matrixTable) {
    let activeTag = 'all';
    const pills = [...matrixCtrl.querySelectorAll('.filter-pill')];
    const searchEl = document.getElementById('model-matrix-search');
    const rows = [...matrixTable.querySelectorAll('tbody tr')];

    function filterMatrix() {
      const q = (searchEl ? searchEl.value : '').trim().toLowerCase();
      let shown = 0;
      rows.forEach(tr => {
        const tags = (tr.dataset.tags || '').split(/\s+/);
        const visible = (activeTag === 'all' || tags.includes(activeTag)) && (!q || tr.textContent.toLowerCase().includes(q));
        tr.style.display = visible ? '' : 'none';
        if (visible) shown++;
      });
      if (matrixCount) matrixCount.textContent = `显示 ${shown} / ${rows.length} 项`;
    }

    pills.forEach(btn => {
      btn.addEventListener('click', () => {
        activeTag = btn.dataset.filter || 'all';
        pills.forEach(p => p.classList.toggle('is-active', p === btn));
        filterMatrix();
      });
    });
    if (searchEl) searchEl.addEventListener('input', filterMatrix);
    filterMatrix();
  }

  /* 7. KaTeX 公式渲染 */
  function initKaTeX() {
    if (typeof window.renderMathInElement !== 'function') return;
    window.renderMathInElement(document.getElementById('article-body') || document.body, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '\\[', right: '\\]', display: true },
        { left: '\\(', right: '\\)', display: false }
      ],
      throwOnError: false,
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
    });
  }

  if (document.readyState === 'complete') initKaTeX();
  else window.addEventListener('load', initKaTeX);
})();
