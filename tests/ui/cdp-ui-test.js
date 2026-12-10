/* Browser smoke test for the recording UI: timeline, speaker board, ready
   donut, projects in the rail. Driven over the Chrome DevTools Protocol, so it
   needs a running `nestor serve` and a browser opened on it. See README.md in
   this folder for the full recipe.
   Env:
     CDP_PORT          debugging port of the browser (default 9222)
     NESTOR_UI_PORT    port of `nestor serve` (default 8766)
     NESTOR_UI_RECORD  recording id to open; default: first done recording with
                       400+ segments (needs word timings and unnamed speakers) */
const DEBUG = process.env.CDP_PORT || 9222;
const UI_PORT = process.env.NESTOR_UI_PORT || 8766;

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function main() {
  const targets = await (await fetch(`http://127.0.0.1:${DEBUG}/json`)).json();
  const page = targets.find((t) => t.type === 'page' && t.url.includes(`127.0.0.1:${UI_PORT}`));
  if (!page) throw new Error('page target not found: ' + JSON.stringify(targets.map(t => t.url)));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = (e) => reject(new Error('ws error ' + (e.message || '')));
  });
  let seq = 0;
  const pending = new Map();
  const problems = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
    if (msg.method === 'Runtime.exceptionThrown') {
      const d = msg.params.exceptionDetails;
      problems.push('EXCEPTION: ' + (d.exception && (d.exception.description || d.exception.value) || d.text));
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      problems.push('CONSOLE: ' + msg.params.args.map((a) => a.value || a.description || '').join(' '));
    } else if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') {
      problems.push('LOG: ' + msg.params.entry.text);
    }
  };
  function send(method, params = {}) {
    return new Promise((resolve) => {
      const id = ++seq;
      pending.set(id, resolve);
      ws.send(JSON.stringify({ id, method, params }));
    });
  }
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Page.enable');
  // start from a clean page: the previous run may have left an unsaved split
  await send('Page.reload', { ignoreCache: true });
  await sleep(800);

  async function ev(expression) {
    const res = await send('Runtime.evaluate', {
      expression, awaitPromise: true, returnByValue: true, userGesture: true,
    });
    const r = res.result || {};
    if (r.exceptionDetails) {
      const d = r.exceptionDetails;
      throw new Error('eval failed: ' + (d.exception && (d.exception.description || d.exception.value) || d.text));
    }
    return r.result ? r.result.value : undefined;
  }

  async function waitFor(expression, timeoutMs = 20000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      try { if (await ev(expression)) return true; } catch (e) { /* keep waiting */ }
      await sleep(250);
    }
    throw new Error('timeout waiting for: ' + expression);
  }

  const results = [];
  function check(name, cond, extra) {
    results.push({ name, ok: !!cond, extra });
    console.log((cond ? 'ok   ' : 'FAIL ') + name + (extra ? ' :: ' + JSON.stringify(extra) : ''));
  }

  await waitFor(`document.readyState === 'complete'`);
  await waitFor(`typeof state !== 'undefined' && document.querySelectorAll('#rail .job').length > 0`, 20000);

  const boot = await ev(`({
    rail: document.querySelectorAll('#rail .job').length,
    legend: (document.getElementById('wave-legend') || {}).innerText || '',
    cut: !!document.getElementById('btn-cut'),
    hover: !!document.getElementById('wave-hover')
  })`);
  check('rail cards loaded', boot.rail >= 1, boot.rail);
  check('legend rendered', /курсор/.test(boot.legend) && /закладка/.test(boot.legend) && /разрез/.test(boot.legend), boot.legend.slice(0, 90));
  check('cut button exists', boot.cut);
  check('hover guide exists', boot.hover);

  // Pick a recording to exercise. The timeline and word-clock checks need a
  // real transcript; the speaker checks need at least one unnamed voice.
  const recordId = process.env.NESTOR_UI_RECORD || await ev(`(() => {
    const done = state.recordings.filter((r) => r.status === 'done');
    const big = done.find((r) => (Array.isArray(r.segments) ? r.segments.length : r.segments || 0) > 400);
    return ((big || done[0] || {}).id) || null;
  })()`);
  if (!recordId) throw new Error('no done recording in the library (set NESTOR_UI_RECORD)');
  await ev(`openRecording(${JSON.stringify(recordId)})`);
  await waitFor(`state.current && state.current.id === ${JSON.stringify(recordId)}`, 15000);
  await waitFor(`isFinite(audio.duration) && audio.duration > 0`, 20000);

  const rec = await ev(`({
    segs: state.current.segments.length,
    clocked: state.current.segments.filter(hasWordClock).length,
    duration: audio.duration,
    header: document.getElementById('rec-sub').innerText,
    probeVersion: state.current.media_probe_version || 0,
    mapLen: Array.isArray(state.current.media_times) ? state.current.media_times.length : -1,
  })`);
  check('record opened', rec.segs > 400, rec.segs);
  check('word clocks present', rec.clocked > 400, rec.clocked);
  check('duration loaded', rec.duration > 3000, rec.duration);
  check('header has no false approx chip', !/тайминги ≈/.test(rec.header), rec.header.slice(0, 120));
  check('old record is re-probed with the time map on open',
    rec.probeVersion >= 3 && rec.mapLen >= 2, rec);

  // ---- Phase 2: speaker board, two lanes, explicit states, card transfer
  const board = await ev(`(() => {
    const panel = document.getElementById('speakers-panel');
    const cols = [...panel.querySelectorAll('.spk-col')];
    const bg = backgroundIds();
    const main = state.speakers.filter((id) => !bg.has(id));
    const review = [...panel.querySelectorAll('.spk-col.review .chip')];
    const done = [...panel.querySelectorAll('.spk-col.done .chip:not(.bg-group)')];
    return {
      width: Math.round(panel.getBoundingClientRect().width),
      cols: cols.map((c) => ({ kind: c.className.replace('spk-col ', ''), head: c.querySelector('.spk-col-head').innerText.replace(/\\s+/g, ' ').trim() })),
      main: main.length, bg: bg.size,
      review: review.map((c) => c.dataset.speaker),
      done: done.map((c) => c.dataset.speaker),
      summary: (panel.querySelector('.spk-summary') || {}).textContent || '',
      reviewState: review.length ? (review[0].querySelector('.spk-state') || {}).innerText : '',
      reviewClass: review.length ? review[0].className : '',
      doneState: done.length ? (done[0].querySelector('.spk-state') || {}).innerText : '',
    };
  })()`);
  check('speaker panel is ~448 px wide', board.width >= 420 && board.width <= 480, board.width);
  check('speaker board has two lanes', board.cols.length === 2, board.cols);
  check('lanes are titled, ready first', /готово/i.test(board.cols[0] && board.cols[0].head) &&
    /требуют разбора/i.test(board.cols[1] && board.cols[1].head), board.cols);
  check('each speaker is in exactly one lane', board.review.length + board.done.length === board.main,
    { main: board.main, review: board.review.length, done: board.done.length, bg: board.bg });
  check('review card shows a state', /без имени|проверьте/.test(board.reviewState), board.reviewState);
  check('review card is marked for review', /need-review/.test(board.reviewClass), board.reviewClass);
  check('summary counts named speakers',
    new RegExp(`готово ${board.done.length} из ${board.main}`).test(board.summary), board.summary);

  const donut = await ev(`(() => {
    const box = document.getElementById('rec-ready');
    const rec = state.current;
    const bg = backgroundIds();
    const total = rec.segments.length;
    const resolved = rec.segments.filter((s) => (state.names[s.speaker] || '').trim() || bg.has(s.speaker)).length;
    const main = state.speakers.filter((id) => !bg.has(id));
    const named = main.filter((id) => (state.names[id] || '').trim()).length;
    const inner = document.getElementById('ready-inner');
    return {
      hidden: box.classList.contains('hidden'),
      pct: document.getElementById('ready-num').textContent,
      expectPct: Math.round((resolved / total) * 100) + '%',
      innerOffset: parseFloat(inner.style.strokeDashoffset),
      expectInner: 2 * Math.PI * 10.5 * (1 - named / main.length),
      tip: box.dataset.tip || '',
    };
  })()`);
  check('readiness donut is visible', !donut.hidden, donut);
  check('outer ring matches resolved rows', donut.pct === donut.expectPct, donut);
  check('inner ring matches named speakers', Math.abs(donut.innerOffset - donut.expectInner) < 0.6, donut);
  check('donut tooltip explains both rings', /Внешнее кольцо/.test(donut.tip) && /из/.test(donut.tip), donut.tip);

  // typing a name must move the card to "Готово" and keep undo working
  const named = await ev(`(() => {
    const panel = document.getElementById('speakers-panel');
    const chip = panel.querySelector('.spk-col.review .chip');
    if (!chip) return { error: 'no review card' };
    const id = chip.dataset.speaker;
    const input = chip.querySelector('input');
    const undoBefore = state.undo.length;
    input.value = 'Тестовое имя';
    input.dispatchEvent(new Event('change', { bubbles: true }));
    const again = panel.querySelector('.chip[data-speaker="' + id + '"]');
    const lane = again ? again.closest('.spk-col').className : '';
    return {
      id, undoBefore,
      lane,
      state: again ? (again.querySelector('.spk-state') || {}).innerText : '',
      moved: again ? again.classList.contains('just-moved') : false,
      summary: (panel.querySelector('.spk-summary') || {}).textContent || '',
      reviewN: panel.querySelectorAll('.spk-col.review .chip').length,
      doneN: panel.querySelectorAll('.spk-col.done .chip:not(.bg-group)').length,
    };
  })()`);
  check('naming moves the card to Готово', !named.error && /done/.test(named.lane), named);
  check('moved card says готово', !named.error && /готово/.test(named.state), named.state);
  check('moved card is flashed', !named.error && named.moved, named);
  check('lanes re-count after the move', !named.error && named.doneN === board.done.length + 1, named);
  check('summary follows the move',
    !named.error && new RegExp(`готово ${board.done.length + 1} из ${board.main}`).test(named.summary),
    named.summary);

  const donut2 = await ev(`(() => ({
    pct: parseFloat(document.getElementById('ready-num').textContent),
    inner: parseFloat(document.getElementById('ready-inner').style.strokeDashoffset),
  }))()`);
  check('donut grows when a voice is named',
    !named.error && donut2.pct >= parseFloat(donut.pct) && donut2.inner < donut.innerOffset,
    { before: donut, after: donut2 });

  const undone = await ev(`(() => {
    undo();
    const panel = document.getElementById('speakers-panel');
    const chip = panel.querySelector('.chip[data-speaker="${named.id}"]');
    return {
      undoAfter: state.undo.length,
      lane: chip ? chip.closest('.spk-col').className : '',
      name: state.names['${named.id}'] || '',
      reviewN: panel.querySelectorAll('.spk-col.review .chip').length,
    };
  })()`);
  check('undo returns the card to review', !named.error && /review/.test(undone.lane), undone);
  check('undo clears the typed name', !named.error && undone.name === '', undone);
  check('undo consumes one step', !named.error && undone.undoAfter === named.undoBefore, undone);

  async function clickAt(x, y) {
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: 1 });
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: 1 });
    await sleep(200);
  }

  // ---- a plain click must seek to the clicked point, not grab a handle
  const geom = await ev(`(() => {
    const seg = state.current.segments.slice().sort((a, b) => (b.end - b.start) - (a.end - a.start))[0];
    const [vs, ve] = viewWindow();
    const r = document.getElementById('wave').getBoundingClientRect();
    const at = (t) => r.left + ((t - vs) / (ve - vs)) * r.width;
    const mid = seg.start + (seg.end - seg.start) * 0.5;
    return { segStart: seg.start, segEnd: seg.end, mid, perPx: (ve - vs) / r.width,
             xMid: at(mid), xEdge: at(seg.start + 0.05),
             left: r.left, top: r.top, width: r.width, height: r.height };
  })()`);
  await ev(`audio.currentTime = toPlayer(0)`);
  await clickAt(geom.xMid, geom.top + 40);
  let afterClick = await ev(`({ t: fromPlayer(audio.currentTime), drag: boundaryDrag.active || splitDrag.active })`);
  const clickTol = Math.max(0.6, geom.perPx * 0.75);   // one screen pixel is ~2.5 s here
  check('click seeks to the clicked point', Math.abs(afterClick.t - geom.mid) < clickTol,
    { want: geom.mid, got: afterClick.t, perPx: geom.perPx, seg: [geom.segStart, geom.segEnd] });
  check('click does not start a drag', !afterClick.drag, afterClick);

  await clickAt(geom.xEdge, geom.top + 40);
  afterClick = await ev(`({ t: fromPlayer(audio.currentTime), drag: boundaryDrag.active || splitDrag.active })`);
  check('click right on a boundary still seeks near it', Math.abs(afterClick.t - geom.segStart) < Math.max(0.6, geom.perPx),
    { want: geom.segStart, got: afterClick.t, perPx: geom.perPx });

  // ---- a pan must not seek
  const panStart = await ev(`fromPlayer(audio.currentTime)`);
  const py = geom.top + geom.height / 2;
  const px = geom.left + geom.width * 0.45;
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: px, y: py, button: 'left', buttons: 1, clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: px + 140, y: py, button: 'left', buttons: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: px + 140, y: py, button: 'left', buttons: 0, clickCount: 1 });
  await sleep(200);
  const afterPan = await ev(`({ t: fromPlayer(audio.currentTime), view: state.view })`);
  check('pan does not seek', Math.abs(afterPan.t - panStart) < 0.01, { before: panStart, after: afterPan.t });
  check('pan changed the view', !!afterPan.view, afterPan.view);

  // ---- Alt+drag moves a boundary and redistributes the words.
  // On the whole-recording view neighbouring turns are less than a pixel apart,
  // so zoom in: a real user grabs a boundary when it is visibly wide.
  await ev(`state.view = null; drawWave();`);
  const bnd = await ev(`(() => {
    const list = state.current.segments;
    for (let i = 1; i < list.length; i++) {
      const h = list[i - 1], t = list[i];
      if (hasWordClock(h) && hasWordClock(t) && t.words.length > 3) {
        state.view = [t.start - 30, t.start + 30];
        drawWave();
        const [vs, ve] = viewWindow();
        const r = document.getElementById('wave').getBoundingClientRect();
        return { x: r.left + ((t.start - vs) / (ve - vs)) * r.width, y: r.top + 50,
                 time: t.start, headId: h.id, tailId: t.id, joined: (h.text + ' ' + t.text).trim() };
      }
    }
    return null;
  })()`);
  if (bnd) {
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: bnd.x, y: bnd.y, button: 'left', buttons: 1, clickCount: 1, modifiers: 1 });
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: bnd.x + 60, y: bnd.y, button: 'left', buttons: 1, modifiers: 1 });
    await sleep(80);
    const dragging = await ev(`({ active: boundaryDrag.active, mark: state.boundaryMark && { ...state.boundaryMark } })`);
    const grabbed = dragging.mark || { head: bnd.headId, tail: bnd.tailId };
    const beforeB = await ev(`(() => {
      const h = state.current.segments.find(s => s.id === '${grabbed.head}');
      const t = state.current.segments.find(s => s.id === '${grabbed.tail}');
      return { headEnd: h.end, tailStart: t.start, joined: (h.text + ' ' + t.text).trim() };
    })()`);
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: bnd.x + 60, y: bnd.y, button: 'left', buttons: 0, clickCount: 1, modifiers: 1 });
    await sleep(200);
    const movedB = await ev(`(() => {
      const h = state.current.segments.find(s => s.id === '${grabbed.head}');
      const t = state.current.segments.find(s => s.id === '${grabbed.tail}');
      return { headEnd: h.end, tailStart: t.start, mark: state.boundaryMark,
               joined: (h.text + ' ' + t.text).trim(),
               headClock: hasWordClock(h), tailClock: hasWordClock(t) };
    })()`);
    check('Alt+drag starts a boundary drag', !!dragging.active && dragging.mark != null, dragging);
    check('Alt+drag grabbed the boundary under the pointer',
      dragging.mark.head === bnd.headId && dragging.mark.tail === bnd.tailId,
      { wanted: [bnd.headId, bnd.tailId], grabbed: [dragging.mark.head, dragging.mark.tail] });
    check('Alt+drag moves the boundary', Math.abs(movedB.tailStart - beforeB.tailStart) > 0.01,
      { before: beforeB.tailStart, after: movedB.tailStart });
    check('Alt+drag keeps words', movedB.headClock && movedB.tailClock, movedB);
    check('Alt+drag keeps the text whole', movedB.joined === beforeB.joined,
      { a: beforeB.joined.slice(0, 60), b: movedB.joined.slice(0, 60) });
  } else {
    check('Alt+drag test found a boundary', false, 'no word-clocked pair');
  }

  // ---- split at the playhead (mutations confined to the disposable library)
  await ev(`save = async () => {}; state.dirty = false; clearTimeout(state.saveTimer); state.view = null; drawWave();`);
  const beforeSplit = await ev(`(() => {
    const s = state.current.segments.find((x) => hasWordClock(x) && x.words.length >= 6);
    const wi = Math.floor(s.words.length / 2);
    return { id: s.id, t: s.words[wi].start, n: state.current.segments.length, text: s.text, wi };
  })()`);
  await ev(`audio.currentTime = toPlayer(${beforeSplit.t} + 0.05)`);
  const splitInfo = await ev(`(() => {
    splitAtPlayhead();
    const m = state.splitMark;
    const h = m ? state.current.segments.find((s) => s.id === m.head) : null;
    const t = m ? state.current.segments.find((s) => s.id === m.tail) : null;
    return {
      n: state.current.segments.length,
      mark: m ? { ...m } : null,
      headClock: !!(h && hasWordClock(h)),
      tailClock: !!(t && hasWordClock(t)),
      cut: t ? t.start : null,
    };
  })()`);
  check('split adds one row', splitInfo.n === beforeSplit.n + 1, { before: beforeSplit.n, after: splitInfo.n });
  check('split leaves a handle', !!splitInfo.mark, splitInfo.mark);
  check('split halves keep word clocks', splitInfo.headClock && splitInfo.tailClock, splitInfo);

  const joined = await ev(`(() => {
    const m = state.splitMark;
    const h = state.current.segments.find(s => s.id === m.head);
    const t = state.current.segments.find(s => s.id === m.tail);
    return { text: (h.text + ' ' + t.text).trim(), headEnd: h.end, tailStart: t.start };
  })()`);
  check('split text stays whole', joined.text === beforeSplit.text, { a: beforeSplit.text.slice(0, 50), b: joined.text.slice(0, 50) });

  // move the handle back to the previous word start and commit
  const moved = await ev(`(() => {
    const m = state.splitMark;
    const h = state.current.segments.find(s => s.id === m.head);
    const t = state.current.segments.find(s => s.id === m.tail);
    const all = h.words.concat(t.words);
    // pick the first boundary after the head's first word so both halves remain
    const target = all[1].start;
    m.time = target;
    commitSplitMark();
    const h2 = state.current.segments.find(s => s.id === m.head);
    const t2 = state.current.segments.find(s => s.id === m.tail);
    return { target, headEnd: h2.end, tailStart: t2.start,
             joined: (h2.text + ' ' + t2.text).trim(),
             headClock: hasWordClock(h2), tailClock: hasWordClock(t2) };
  })()`);
  check('handle drag moves the boundary', Math.abs(moved.headEnd - moved.target) < 0.01 && Math.abs(moved.tailStart - moved.target) < 0.01, moved);
  check('handle drag keeps the text', moved.joined === beforeSplit.text);
  check('handle drag keeps clocks', moved.headClock && moved.tailClock, moved);

  // ---- editing the text must keep the word clock of the surviving words
  const edit = await ev(`(() => {
    const seg = state.current.segments.find((s) => hasWordClock(s) && s.words.length >= 8);
    if (!seg) return { error: 'no word-clocked segment' };
    const row = document.querySelector('.seg[data-id="' + seg.id + '"] .txt');
    if (!row) return { error: 'row not rendered' };
    const before = { text: seg.text, n: seg.words.length,
                     first: seg.words[0].start, last: seg.words[seg.words.length - 1].start,
                     lastText: seg.words[seg.words.length - 1].text };
    row.focus();
    const tokens = seg.text.split(/\\s+/).filter(Boolean);
    // a small edit inside one word: the rest of the clock must survive
    tokens[1] = tokens[1] + '!';
    row.textContent = tokens.join(' ');
    row.dispatchEvent(new InputEvent('input', { bubbles: true }));
    row.blur();
    return {
      before,
      after: { text: seg.text, n: seg.words ? seg.words.length : 0,
               clock: hasWordClock(seg),
               first: seg.words && seg.words[0] ? seg.words[0].start : null,
               last: seg.words && seg.words.length ? seg.words[seg.words.length - 1].start : null },
      expected: tokens.length,
    };
  })()`);
  check('text edit keeps the word clock', !edit.error && edit.after.clock, edit.error || edit.after);
  check('text edit keeps the word count', !edit.error && edit.after.n === edit.expected,
    { expected: edit.expected, got: edit.after.n });
  check('text edit keeps the first timing', !edit.error && edit.after.first === edit.before.first,
    { before: edit.before && edit.before.first, after: edit.after && edit.after.first });
  check('text edit keeps the last timing', !edit.error && edit.after.last === edit.before.last,
    { before: edit.before && edit.before.last, after: edit.after && edit.after.last });
  check('text edit actually changed the text', !edit.error && edit.after.text !== edit.before.text,
    { before: edit.before && edit.before.text, after: edit.after && edit.after.text });

  // ---- projects in the rail: empty section, drag&drop, header actions
  const created = await ev(`(async () => {
    const res = await fetch('/api/projects', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Тестовый проект' }),
    });
    const p = await res.json();
    await loadProjects();
    await loadRail();
    return p;
  })()`);
  check('project created via API', !!created && !!created.id, created);

  const emptySec = await ev(`(() => {
    const s = document.querySelector('.rail-section[data-project="${created.id}"]');
    return {
      ok: !!s,
      hint: s ? ((s.querySelector('.rail-empty') || {}).textContent || '') : '',
      more: s ? !!s.querySelector('.rail-section-more') : false,
    };
  })()`);
  check('empty project stays visible in the rail', emptySec.ok, emptySec);
  check('empty project invites a drop', /перетащите/i.test(emptySec.hint), emptySec.hint);
  check('project header has actions', emptySec.more, emptySec);

  const dragBefore = await ev(`(() => {
    const rec = state.recordings.find((r) => (r.project || '') !== '${created.id}');
    return rec ? { id: rec.id, project: rec.project || '' } : null;
  })()`);

  const dragged = await ev(`(async () => {
    const rec = state.recordings.find((r) => r.id === '${dragBefore.id}');
    const card = document.querySelector('.job[data-id="' + rec.id + '"]');
    const section = document.querySelector('.rail-section[data-project="${created.id}"]');
    if (!card || !section) return { error: 'missing card or section' };
    const dt = new DataTransfer();
    card.dispatchEvent(new DragEvent('dragstart', { bubbles: true, cancelable: true, dataTransfer: dt }));
    section.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: dt }));
    const highlighted = section.classList.contains('drop-target');
    section.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
    card.dispatchEvent(new DragEvent('dragend', { bubbles: true, dataTransfer: dt }));
    await new Promise((r) => setTimeout(r, 800));
    const after = state.recordings.find((r) => r.id === rec.id);
    const moved = document.querySelector('.rail-section[data-project="${created.id}"]');
    return {
      highlighted,
      project: after ? after.project || '' : 'missing',
      count: moved ? moved.querySelector('.pcount').textContent : '',
      flash: !!(moved && moved.querySelector('.job[data-id="' + rec.id + '"].just-moved')),
      open: moved ? moved.classList.contains('open') : false,
    };
  })()`);
  check('dragover highlights the project section', dragged.highlighted, dragged);
  check('drop moves the recording into the project', dragged.project === created.id, dragged);
  check('moved record is counted in the project', dragged.count === '1', dragged);
  check('destination opens and the card flashes', dragged.open && dragged.flash, dragged);

  const menu = await ev(`(() => {
    const sec = document.querySelector('.rail-section[data-project="${created.id}"]');
    const more = sec && sec.querySelector('.rail-section-more');
    if (!more) return { error: 'no kebab' };
    more.click();
    const pop = document.getElementById('project-menu');
    return {
      open: !!pop,
      items: pop ? [...pop.querySelectorAll('button')].map((b) => b.textContent) : [],
      expanded: more.getAttribute('aria-expanded'),
    };
  })()`);
  check('project menu opens from the header', menu.open, menu);
  check('menu offers rename, colour, manage, delete',
    ['Переименовать…', 'Цвет…', 'Управление проектами…', 'Удалить…']
      .every((x) => (menu.items || []).includes(x)), menu.items);
  check('header button reports the open menu', menu.expanded === 'true', menu);

  const colors = await ev(`(async () => {
    const pop = document.getElementById('project-menu');
    [...pop.querySelectorAll('button')].find((b) => b.textContent === 'Цвет…').click();
    const cp = document.getElementById('project-colors');
    if (!cp) return { error: 'no colours' };
    const sw = [...cp.querySelectorAll('button')];
    const data = await (await fetch('/api/projects')).json();
    const before = (data.projects.find((p) => p.id === '${created.id}') || {}).color || '';
    const target = sw.find((b) => b.dataset.tip.toLowerCase() !== before.toLowerCase()) || sw[0];
    const bg = target.style.background;
    target.click();
    await new Promise((r) => setTimeout(r, 800));
    const again = await (await fetch('/api/projects')).json();
    const fresh = again.projects.find((p) => p.id === '${created.id}');
    const dot = document.querySelector('.rail-section[data-project="${created.id}"] .pdot');
    return {
      n: sw.length,
      wanted: target.dataset.tip,
      saved: fresh && fresh.color,
      dot: dot && dot.style.background,
      bg,
      closed: !document.getElementById('project-colors'),
    };
  })()`);
  check('colour picker offers the whole palette', colors.n === 12, colors.n);
  check('picked colour is saved', !!colors.saved && colors.saved.toLowerCase() === (colors.wanted || '').toLowerCase(), colors);
  check('section dot follows the colour', !!colors.dot && colors.dot === colors.bg, colors);
  check('colour popup closes after picking', colors.closed, colors);

  const renamed = await ev(`(async () => {
    const sec = document.querySelector('.rail-section[data-project="${created.id}"]');
    sec.querySelector('.rail-section-more').click();
    const pop = document.getElementById('project-menu');
    [...pop.querySelectorAll('button')].find((b) => b.textContent === 'Переименовать…').click();
    const input = document.getElementById('rp-name');
    if (!input) return { error: 'no rename dialog' };
    input.value = 'Тестовый проект 2';
    document.getElementById('rp-ok').click();
    await new Promise((r) => setTimeout(r, 900));
    const data = await (await fetch('/api/projects')).json();
    const fresh = data.projects.find((p) => p.id === '${created.id}');
    const again = document.querySelector('.rail-section[data-project="${created.id}"] .pname');
    return {
      name: fresh && fresh.name,
      label: again && again.textContent,
      modalClosed: document.getElementById('modal').classList.contains('hidden'),
    };
  })()`);
  check('rename from the rail menu saves', renamed.name === 'Тестовый проект 2', renamed);
  check('section label follows the rename', renamed.label === 'Тестовый проект 2', renamed);
  check('rename dialog closes back to the rail', renamed.modalClosed, renamed);

  const deleted = await ev(`(async () => {
    const sec = document.querySelector('.rail-section[data-project="${created.id}"]');
    sec.querySelector('.rail-section-more').click();
    const pop = document.getElementById('project-menu');
    [...pop.querySelectorAll('button')].find((b) => b.textContent === 'Удалить…').click();
    const none = document.getElementById('dp-none');
    if (!none) return { error: 'no delete dialog' };
    none.click();
    await new Promise((r) => setTimeout(r, 1000));
    const data = await (await fetch('/api/projects')).json();
    const rec = state.recordings.find((r) => r.id === '${dragBefore.id}');
    return {
      gone: !data.projects.some((p) => p.id === '${created.id}'),
      sectionGone: !document.querySelector('.rail-section[data-project="${created.id}"]'),
      recProject: rec ? rec.project || '' : 'missing',
      modalClosed: document.getElementById('modal').classList.contains('hidden'),
    };
  })()`);
  check('delete from the rail menu removes the project', deleted.gone && deleted.sectionGone, deleted);
  check('its recording goes back to «Без проекта»', deleted.recProject === '', deleted);
  check('delete dialog closes back to the rail', deleted.modalClosed, deleted);

  // ---- P1: a speaker keeps its colour when it is named or moved between lanes
  const colorsNow = `(() => {
    const out = {};
    for (const chip of document.querySelectorAll('#speakers-panel .chip[data-speaker]')) {
      const sw = chip.querySelector('.swatch');
      if (sw) out[chip.dataset.speaker] = getComputedStyle(sw).backgroundColor;
    }
    return out;
  })()`;
  const colorsBefore = await ev(colorsNow);
  const colorTarget = await ev(`(() => {
    const chip = document.querySelector('#speakers-panel .spk-col.review .chip[data-speaker]:not(.bg-group)');
    return chip ? chip.dataset.speaker : null;
  })()`);
  const renamedColor = await ev(`(async () => {
    const id = ${JSON.stringify(colorTarget)};
    const chip = document.querySelector('#speakers-panel .chip[data-speaker="' + id + '"]');
    if (!chip) return { error: 'no chip' };
    const before = getComputedStyle(chip.querySelector('.swatch')).backgroundColor;
    const input = chip.querySelector('input');
    input.value = 'Тест Цвет';
    input.dispatchEvent(new Event('change', { bubbles: true }));
    await new Promise((r) => setTimeout(r, 400));
    const after = document.querySelector('#speakers-panel .chip[data-speaker="' + id + '"]');
    return {
      before,
      after: after ? getComputedStyle(after.querySelector('.swatch')).backgroundColor : '',
      name: state.names[id] || '',
      lane: after ? after.closest('.spk-col').className : '',
    };
  })()`);
  check('naming keeps the speaker colour', !!renamedColor.before && renamedColor.before === renamedColor.after, renamedColor);
  const colorsAfter = await ev(colorsNow);
  const drifted = Object.keys(colorsBefore).filter((id) => colorsAfter[id] && colorsAfter[id] !== colorsBefore[id]);
  check('renaming does not repaint the other chips', !!colorTarget && drifted.length === 0, drifted);
  check('named speaker moves to the done lane', /done/.test(renamedColor.lane) && renamedColor.name === 'Тест Цвет', renamedColor);

  const undoneColor = await ev(`(async () => {
    undo();
    await new Promise((r) => setTimeout(r, 300));
    const chip = document.querySelector('#speakers-panel .chip[data-speaker=${JSON.stringify(colorTarget)}]');
    return {
      name: state.names[${JSON.stringify(colorTarget)}] || '',
      lane: chip ? chip.closest('.spk-col').className : '',
      color: chip ? getComputedStyle(chip.querySelector('.swatch')).backgroundColor : '',
    };
  })()`);
  check('undo returns the speaker to review with its colour',
    undoneColor.name === '' && /review/.test(undoneColor.lane) &&
    undoneColor.color === (colorsBefore[colorTarget] || ''), undoneColor);

  // ---- the transcript clock and the <audio> clock: without a map seeking
  //      adds media_offset, highlighting and the karaoke subtract it back.
  const sync = await ev(`(() => {
    const savedOffset = state.current.media_offset;
    const savedTimes = state.current.media_times;
    state.current.media_times = [];
    state.current.media_offset = 2;
    state.playerAnchor = null;
    const seg = state.current.segments.find((s) => hasWordClock(s) && s.words.length > 3)
      || state.current.segments[0];
    seek(seg.start + 0.05);
    highlightActiveSegment();
    markCurrentWord();
    const out = {
      offset: mediaOffset(),
      wantPlayer: seg.start + 2.05,
      player: audio.currentTime,
      transcript: fromPlayer(audio.currentTime),
      wantActive: seg.id,
      active: state.activeId,
      word: (document.querySelector('#segments .txt .w-now') || {}).textContent || '',
    };
    state.current.media_offset = savedOffset;
    state.current.media_times = savedTimes;
    state.playerAnchor = null;
    seek(seg.start);
    return out;
  })()`);
  check('seek adds media_offset to the player clock without a map',
    Math.abs(sync.player - sync.wantPlayer) < 0.05, sync);
  check('highlight subtracts media_offset back to transcript time',
    sync.active === sync.wantActive, sync);
  check('the player clock reads back as transcript time',
    Math.abs(sync.transcript - (sync.wantPlayer - 2)) < 0.05, sync);

  // ---- with media_times the map replaces the constant offset.  A drifting
  //      recorder needs a growing shift, so the map must win and the seek must
  //      still land on the requested transcript second after a round trip.
  const mapped = await ev(`(() => {
    const savedOffset = state.current.media_offset;
    const savedTimes = state.current.media_times;
    // sample -> player: +1 s at the start, +5 s by 100 s, +9 s by 200 s.
    state.current.media_times = [[0, 1], [100, 105], [200, 209]];
    state.current.media_offset = 1;   // must be ignored while the map is set
    state.playerAnchor = null;
    const samples = [0, 50, 100, 150, 200];
    const toPlayer = samples.map((t) => sampleToPlayer(t));
    const roundTrip = samples.map((t) => playerToSample(sampleToPlayer(t)));
    // An anchor freezes the shift while the browser plays samples one to one.
    const anchorSample = 120;
    const anchorAt = sampleToPlayer(anchorSample);
    anchorPlayer(anchorAt, anchorSample);
    const during = [0, 5, 10].map((d) => fromPlayer(anchorAt + d));
    state.current.media_offset = savedOffset;
    state.current.media_times = savedTimes;
    state.playerAnchor = null;
    return { toPlayer, roundTrip, during, anchorSample, anchorAt };
  })()`);
  check('media_times maps sample seconds onto the player timeline',
    Math.abs(mapped.toPlayer[0] - 1) < 0.001 &&
    Math.abs(mapped.toPlayer[1] - 53) < 0.001 &&
    Math.abs(mapped.toPlayer[2] - 105) < 0.001 &&
    Math.abs(mapped.toPlayer[3] - 157) < 0.001 &&
    Math.abs(mapped.toPlayer[4] - 209) < 0.001, mapped);
  check('the sample <-> player round trip is exact',
    mapped.roundTrip.every((t, i) => Math.abs(t - [0, 50, 100, 150, 200][i]) < 0.001), mapped);
  check('playback after a seek keeps a constant transcript shift',
    Math.abs(mapped.during[0] - 120) < 0.001 &&
    Math.abs(mapped.during[1] - 125) < 0.001 &&
    Math.abs(mapped.during[2] - 130) < 0.001, mapped);

  // ---- job progress: four stages, a stage-local percent and an estimate from
  //      finished runs.  The old bar squeezed the whole run into bands that did
  //      not match the time spent, so it read 16% for a job halfway through
  //      diarization and stuck at 95% for minutes.
  const progress = await ev(`(() => {
    const done = (id, at, st) => ({
      id, status: 'done', created_at: at, duration: 3600, stage_seconds: st,
    });
    const recs = [
      done('d1', '2026-01-01T00:00:00+00:00', {
        decode: 54, diarization: 360, transcription: 900, voiceprints: 36, names: 18 }),
      done('d2', '2026-01-02T00:00:00+00:00', {
        decode: 54, diarization: 540, transcription: 720, voiceprints: 36, names: 18 }),
    ];
    const cal = progressCalibration(recs);
    const run = (p, mode) => jobProgress({
      status: 'running', progress: p, duration: 3600, run_meta: { mode: mode || 'full' },
    }, cal);
    return {
      cal,
      decode: run(0.03),
      diarStart: run(0.07),
      diarHalf: run(0.16),
      transStart: run(0.25),
      transHalf: run(0.60),
      voices: run(0.96),
      gap: run(0.15, 'transcribe'),
      speakers: run(0.5, 'speakers'),
      transcribe: run(0.5, 'transcribe'),
      queued: jobProgress({ status: 'queued', progress: 0, duration: 3600 }, cal),
      noHistory: jobProgress({ status: 'running', progress: 0.16, duration: 3600 },
        progressCalibration([])),
    };
  })()`);
  check('calibration takes the median rate of finished runs',
    progress.cal.runs === 2 &&
    Math.abs(progress.cal.rates.decode - 0.015) < 1e-9 &&
    Math.abs(progress.cal.rates.diarization - 0.125) < 1e-9 &&
    Math.abs(progress.cal.rates.transcription - 0.225) < 1e-9 &&
    Math.abs(progress.cal.rates.voices - 0.015) < 1e-9, progress.cal);
  check('progress bands map to the four stages',
    progress.decode.key === 'decode' && progress.decode.index === 0 &&
    progress.diarStart.key === 'diarization' && progress.diarStart.index === 1 &&
    progress.transStart.key === 'transcription' && progress.transStart.index === 2 &&
    progress.voices.key === 'voices' && progress.voices.index === 3, {
      keys: [progress.decode.key, progress.diarStart.key,
        progress.transStart.key, progress.voices.key],
    });
  check('the percent is the share of the current stage',
    progress.decode.pct === 20 && progress.diarHalf.pct === 50 &&
    progress.transHalf.pct === 50 && progress.voices.pct === 20, {
      decode: progress.decode.pct, diar: progress.diarHalf.pct,
      trans: progress.transHalf.pct, voices: progress.voices.pct,
    });
  check('the estimate shrinks as the job advances and never goes negative',
    progress.decode.eta > progress.diarHalf.eta &&
    progress.diarHalf.eta > progress.transHalf.eta &&
    progress.transHalf.eta > progress.voices.eta &&
    progress.voices.eta > 0, {
      decode: progress.decode.eta, diar: progress.diarHalf.eta,
      trans: progress.transHalf.eta, voices: progress.voices.eta,
    });
  check('the estimate uses the remaining stages of this mode',
    Math.abs(progress.diarHalf.eta - 1089) < 1 &&
    Math.abs(progress.speakers.eta - 284.1) < 1 &&
    Math.abs(progress.transcribe.eta - 574.9) < 1, {
      full: progress.diarHalf.eta, speakers: progress.speakers.eta,
      transcribe: progress.transcribe.eta,
    });
  check('speakers-only and transcribe runs mark the missing stage',
    progress.speakers.keys.join(',') === 'decode,diarization,voices' &&
    progress.transcribe.keys.join(',') === 'decode,transcription,voices' &&
    progress.speakers.label === 'Спикеры' &&
    progress.transcribe.label === 'Расшифровка', {
      speakers: progress.speakers.keys, transcribe: progress.transcribe.keys,
    });
  check('a gap between bands belongs to the next stage at its start',
    progress.gap.label === 'Расшифровка' && progress.gap.pct === 0, progress.gap);
  check('a queued job has no percent, and no history means no ETA',
    progress.queued.indeterminate && progress.noHistory.eta === null &&
    progress.noHistory.indeterminate === false, {
      queued: progress.queued.indeterminate, eta: progress.noHistory.eta,
    });

  const widget = await ev(`(() => {
    const saved = state.recordings;
    const done = {
      id: 'd1', status: 'done', created_at: '2026-01-01T00:00:00+00:00',
      duration: 3600,
      stage_seconds: { decode: 54, diarization: 360, transcription: 900,
        voiceprints: 36, names: 18 },
    };
    const runJob = {
      id: 'j1', filename: 'первая.webm', status: 'running', stage: 'diarization',
      progress: 0.16, duration: 3600, elapsed_sec: 310, run_meta: { mode: 'full' },
    };
    const queuedJob = {
      id: 'j2', filename: 'вторая.webm', status: 'queued', stage: 'starting',
      progress: 0, duration: 600,
    };
    state.recordings = [done, runJob, queuedJob];
    state.cal = null;
    refreshActivity();
    const bar = document.getElementById('activity');
    const track = document.getElementById('activity-track');
    const segs = [...bar.querySelectorAll('.pseg')];
    const out = {
      hidden: bar.classList.contains('hidden'),
      segs: segs.length,
      active: segs.findIndex((el) => el.classList.contains('active')),
      done: segs.map((el) => el.classList.contains('done')),
      skipped: segs.map((el) => el.classList.contains('skipped')),
      widths: segs.map((el) => el.firstElementChild.style.width),
      sub: document.getElementById('brand-sub').textContent,
      tip: bar.dataset.tip || '',
      indeterminate: track.classList.contains('indeterminate'),
      status: bar.dataset.status,
    };
    state.recordings = [queuedJob];
    state.cal = null;
    refreshActivity();
    out.queuedSub = document.getElementById('brand-sub').textContent;
    out.queuedIndeterminate = track.classList.contains('indeterminate');
    out.queuedStatus = bar.dataset.status;
    state.recordings = [];
    state.cal = null;
    refreshActivity();
    out.emptyHidden = bar.classList.contains('hidden');
    out.emptySub = document.getElementById('brand-sub').textContent;
    state.recordings = saved;
    state.cal = null;
    state.activityId = null;
    refreshActivity();
    return out;
  })()`);
  check('the widget is four stage segments with the running job selected',
    !widget.hidden && widget.segs === 4 && widget.active === 1 &&
    widget.done[0] === true && widget.done[1] === false &&
    widget.skipped.every((flag) => !flag), widget);
  check('the active segment fills by the stage share, not the raw band',
    widget.widths[0] === '100%' && widget.widths[1] === '50%' &&
    widget.widths[2] === '0%' && widget.widths[3] === '0%', widget.widths);
  check('the line names the stage, its share and the estimate',
    /Спикеры · 50%/.test(widget.sub) && /осталось ≈19 мин/.test(widget.sub) &&
    /в обработке: 2/.test(widget.sub), widget.sub);
  check('the hover hint lists every job in flight',
    /Идёт обработка: 2/.test(widget.tip) && /▶ первая\.webm/.test(widget.tip) &&
    /вторая\.webm — в очереди/.test(widget.tip), widget.tip);
  check('a lone queued job runs the indeterminate bar and says so',
    widget.queuedStatus === 'queued' && widget.queuedIndeterminate &&
    widget.queuedSub === 'в очереди', widget.queuedSub);
  check('with nothing running the widget hides and the brand line returns',
    widget.emptyHidden &&
    widget.emptySub === 'расшифровка записей · локально, на процессоре',
    widget.emptySub);

  // stop any pending save of the disposable copy
  await ev(`state.dirty = false; clearTimeout(state.saveTimer);`);

  await sleep(300);
  check('no runtime exceptions', problems.length === 0, problems.slice(0, 6));

  const failed = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - failed} passed, ${failed} failed`);
  ws.close();
  process.exit(failed ? 1 : 0);
}

main().catch((e) => { console.error('FATAL', e); process.exit(2); });
