(() => {
  const voices = [["shubh_enhi_ads", "Shubh"], ["dev_en_conversational", "Dev"], ["aparna_en_edtech", "Aparna"], ["ritu_en_edtech", "Ritu"], ["ishita_enhi_companion", "Ishita"]];
  let selected = voices[0][0];
  try {
    const saved = localStorage.getItem('unfoldVoice');
    if (voices.some(v => v[0] === saved)) selected = saved;
  } catch (_) {}
  window.unfoldSpeaker = selected;
  const panel = document.querySelector('.voice-picker');
  if (!panel) return;
  const select = document.querySelector('select[data-key="voice"]');
  if (!select) return;
  const button = panel.querySelector('button');
  const status = panel.querySelector('[role=status]');
  select.value = selected;
  const card = document.querySelector('#choice-row select.pick[aria-label="Voice"]');
  if (card) { card.value = selected; card.dispatchEvent(new Event('change', { bubbles: true })); }
  let audio = null, url = '', pending = null;
  function stop() {
    if (pending) pending.abort();
    pending = null;
    if (audio) audio.pause();
    audio = null;
    if (url) URL.revokeObjectURL(url);
    url = '';
    button.textContent = 'Play sample';
  }
  select.addEventListener('change', () => {
    stop();
    window.unfoldSpeaker = select.value;
    try { localStorage.setItem('unfoldVoice', select.value); } catch (_) {}
    status.textContent = 'Voice selected';
  });
  button.addEventListener('click', async () => {
    if (audio || pending) { stop(); status.textContent = ''; return; }
    const controller = pending = new AbortController();
    button.textContent = 'Stop sample';
    status.textContent = 'Loading audio…';
    try {
      const response = await fetch(window.unfoldApiUrl('/api/tts'), {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({speaker: select.value, language_code: 'en-IN',
          text: 'Welcome to Unfold. Today we will learn how artificial intelligence finds patterns in data.'}),
        signal: controller.signal
      });
      if (!response.ok) throw new Error('Voice preview is unavailable.');
      const blob = await response.blob();
      if (pending !== controller) return;
      pending = null;
      url = URL.createObjectURL(blob);
      audio = new Audio(url);
      audio.onended = () => { stop(); status.textContent = 'Voice selected'; };
      audio.onerror = () => { stop(); status.textContent = 'Could not play audio.'; };
      await audio.play();
      status.textContent = 'Playing sample';
    } catch (error) {
      if (pending !== controller && controller.signal.aborted) return;
      stop();
      status.textContent = error instanceof TypeError ? 'Cannot reach the server. Check that it is running.' : (error.message || 'Could not play audio.');
    }
  });
})();

