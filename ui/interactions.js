() => {
  const root = document.querySelector('.gradio-container');
  if (!root || root.dataset.vppReady) return;
  root.dataset.vppReady = 'true';
  const toggle = root.querySelector('#theme-toggle');
  const setTheme = (dark) => {
    root.dataset.vppTheme = dark ? 'dark' : 'light';
    toggle.setAttribute('aria-pressed', String(dark));
    toggle.querySelector('.long').textContent = dark ? 'Light mode' : 'Dark mode';
    toggle.querySelector('.short').textContent = dark ? 'Light' : 'Dark';
    toggle.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
  };
  if (toggle) {
    setTheme(false);
    toggle.addEventListener('click', () => setTheme(root.dataset.vppTheme !== 'dark'));
  }
  // Gradio's progress element is mouse-only. Keep its player and use a
  // native range input for the same timeline, including keyboard seeking.
  const mediaNames = [['original','Original unprotected video'],['processed','Processed video']];
  const setLabel = (node, label) => {
    if (node && node.getAttribute('aria-label') !== label) node.setAttribute('aria-label', label);
  };
  function syncMedia(panel, name) {
    const video = panel.querySelector('video');
    if (!video) return;
    setLabel(video, name);
    const play = panel.querySelector('[data-vpp-play], [aria-label="play-pause-replay-button"]');
    if (play) {
      play.dataset.vppPlay = '';
      setLabel(play, (video.paused ? 'Play ' : 'Pause ') + name.toLowerCase());
    }
    const full = panel.querySelector('[data-vpp-full], [aria-label="full-screen"]');
    if (full) {
      full.dataset.vppFull = '';
      setLabel(full, 'Toggle full screen for ' + name.toLowerCase());
    }
    setLabel(panel.querySelector('.volume-button'), 'Adjust volume for ' + name.toLowerCase());
    const progress = panel.querySelector('.controls progress');
    if (!progress) return;
    let seek = progress.parentElement.querySelector('.vpp-seek');
    if (!seek) {
      seek = document.createElement('input');
      seek.type = 'range';
      seek.className = 'vpp-seek';
      seek.min = '0';
      seek.step = '0.1';
      setLabel(seek, 'Seek ' + name.toLowerCase());
      progress.before(seek);
    }
    progress.classList.add('vpp-replaced-seek');
    const valid = Number.isFinite(video.duration) && video.duration > 0;
    if (seek.disabled === valid) seek.disabled = !valid;
    seek.max = valid ? String(video.duration) : '1';
    seek.value = valid ? String(video.currentTime) : '0';
    seek.setAttribute('aria-valuetext', video.currentTime.toFixed(1) + ' seconds');
  }
  root.addEventListener('input', event => {
    if (!event.target.matches('.vpp-seek')) return;
    const video = event.target.closest('#original,#processed')?.querySelector('video');
    if (video && Number.isFinite(video.duration))
      video.currentTime = Math.min(video.duration, Math.max(0, Number(event.target.value)));
  }, true);
  for (const event of ['loadedmetadata','durationchange','timeupdate','play','pause','ended']) {
    root.addEventListener(event, e => {
      if (e.target.tagName !== 'VIDEO') return;
      const panel = e.target.closest('#original,#processed');
      const name = mediaNames.find(([id]) => id === panel?.id)?.[1];
      if (name) syncMedia(panel, name);
    }, true);
  }
  // Gradio's native video/file widgets rerender on input/output updates.
  // Name the real media groups and upload control, not their decorative icons.
  const repairNames = () => {
    for (const [id, name] of mediaNames) {
      const panel = root.querySelector('#'+id);
      if (!panel) continue;
      for (const node of panel.querySelectorAll('div[aria-label]:not([role])')) node.setAttribute('role','group');
      syncMedia(panel, name);
    }
    const upload = root.querySelector('#upload');
    if (upload) {
      const filename = upload.querySelector('.filename')?.getAttribute('aria-label');
      for (const link of upload.querySelectorAll('a.download-link')) {
        const visible = link.innerText.trim().replace(/\s+/g, ' ');
        const label = [visible, 'Download original', filename || 'video'].filter(Boolean).join(' · ');
        if (link.getAttribute('aria-label') !== label) link.setAttribute('aria-label',label);
      }
      for (const b of upload.querySelectorAll('button')) {
        b.removeAttribute('aria-dropeffect');
        const text = b.innerText.trim();
        if (text && /upload|drop/i.test(text)) {
          const label = text.replace(/\s+/g,' ');
          if (b.getAttribute('aria-label') !== label) b.setAttribute('aria-label',label);
        }
      }
    }
  };
  // Keep the live region mounted when Gradio replaces the status HTML.
  const live = document.createElement('div');
  live.className = 'vpp-live';
  live.setAttribute('role', 'status');
  live.setAttribute('aria-live', 'polite');
  live.setAttribute('aria-atomic', 'true');
  root.append(live);
  const status = () => root.querySelector('#status .vpp-status');
  const isBusy = () => status()?.dataset.busy === 'true';
  let lastNode, lastPhase, lastDetail, pending, pendingTimer, restoreFocus = false, scheduled = false;

  function clearPending() {
    pending = null;
    clearTimeout(pendingTimer);
    delete root.dataset.vppPending;
  }
  function beginPending(action) {
    clearPending();
    pending = action;
    root.dataset.vppPending = 'true';
    // A transport/queue rejection may never reach the backend. The server
    // still validates submission tokens; this short UI guard is not a lock.
    pendingTimer = setTimeout(clearPending, 10000);
  }
  function blocked(target) {
    if (!(target instanceof Element)) return false;
    if (isBusy() || pending === 'process' || pending === 'source')
      return !!target.closest('#settings, #download');
    return pending === 'settings' && !!target.closest('#process, #download');
  }
  function stop(event) {
    event.preventDefault();
    event.stopImmediatePropagation();
  }
  root.addEventListener('pointerdown', event => {
    if (!event.target.closest('#process')) restoreFocus = false;
    if (blocked(event.target)) stop(event);
  }, true);
  root.addEventListener('keydown', event => {
    if (event.key !== 'Tab' && event.key !== 'Escape' && blocked(event.target)) stop(event);
  }, true);
  root.addEventListener('focusin', event => {
    if (event.target !== document.body && !event.target.closest('#process')) restoreFocus = false;
  }, true);
  root.addEventListener('click', event => {
    if (blocked(event.target)) { stop(event); return; }
    const process = event.target.closest('#process');
    if (process && !process.disabled) {
      restoreFocus = document.activeElement === process;
      beginPending('process');
    } else if (event.target.closest('#upload button') && !root.querySelector('#upload input[type=file]')) {
      beginPending('source');
    }
  }, true);
  root.addEventListener('change', event => {
    if (event.target.matches('#upload input[type=file]') && event.target.files?.length)
      beginPending('source');
  }, true);
  root.addEventListener('drop', event => {
    if (!event.target.closest('#upload')) return;
    if (blocked(event.target)) { stop(event); return; }
    if (event.dataTransfer?.files.length) beginPending('source');
  }, true);
  root.addEventListener('input', event => {
    if (event.target.closest('#intensity, #audio') && status()?.dataset.phase === 'complete')
      beginPending('settings');
  }, true);

  function sync() {
    scheduled = false;
    repairNames();
    const current = status();
    if (!current) return;
    const phase = current.dataset.phase;
    const detail = current.querySelector('p')?.textContent;
    // Native disabled controls lose focus. Restore it once Gradio has
    // actually enabled the same control, unless the user moved elsewhere.
    if (current.dataset.busy === 'false' && restoreFocus && !pending) {
      const button = root.querySelector('#process');
      if (button && !button.disabled) {
        if (document.activeElement === document.body)
          button.focus({preventScroll: true});
        restoreFocus = false;
      }
    }
    if (current === lastNode && phase === lastPhase && detail === lastDetail) return;
    lastNode = current;
    lastDetail = detail;
    if (pending) clearPending();
    // Announce actual phase changes, not every progress tick. The bar itself
    // remains queryable with its current frame count by assistive technology.
    if (phase !== lastPhase) {
      lastPhase = phase;
      live.textContent = current.querySelector('h2')?.textContent +
        (current.dataset.busy === 'false' ? '. ' + current.querySelector('p')?.textContent : '');
    }
  }
  sync();
  new MutationObserver(() => {
    // Microtasks also run when a browser tab is hidden or minimized.
    if (!scheduled) { scheduled = true; queueMicrotask(sync); }
  }).observe(root,{childList:true,subtree:true,characterData:true,
                   attributes:true,attributeFilter:['data-phase','data-busy','disabled','aria-disabled']});
}
