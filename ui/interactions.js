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
  // Gradio's native video/file widgets rerender on input/output updates.
  // Name the real media groups and upload control, not their decorative icons.
  const repairNames = () => {
    for (const [id, name] of [['original','Original unprotected video'],['processed','Processed video']]) {
      const panel = root.querySelector('#'+id);
      if (!panel) continue;
      for (const node of panel.querySelectorAll('div[aria-label]:not([role])')) node.setAttribute('role','group');
      for (const seek of panel.querySelectorAll('[role="progressbar"]')) {
        if (!seek.closest('[data-testid="status-tracker"]') && !seek.getAttribute('aria-label'))
          seek.setAttribute('aria-label', name + ' playback position');
      }
      const v = panel.querySelector('video');
      if (v && v.getAttribute('aria-label') !== name) v.setAttribute('aria-label',name);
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
        const text = b.innerText.trim();
        if (text && /upload|drop/i.test(text)) {
          const label = text.replace(/\s+/g,' ');
          if (b.getAttribute('aria-label') !== label) b.setAttribute('aria-label',label);
        }
      }
    }
  };
  repairNames();
  new MutationObserver(repairNames).observe(root,{childList:true,subtree:true});
}