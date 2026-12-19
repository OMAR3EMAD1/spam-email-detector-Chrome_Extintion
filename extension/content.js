// Injected into the current Gmail tab ONLY when the user clicks "Check Email".
// It reads the text of the message that is open and returns it to the popup.
// It never sends anything anywhere and never executes the text it reads.
(() => {
  const MAX_CHARS = 50000;

  const visible = (el) => el.getClientRects().length > 0;
  const clean = (s) => (s || '').replace(/\u00a0/g, ' ').replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();

  if (location.hostname !== 'mail.google.com') {
    return { ok: false, error: 'not_gmail' };
  }

  // Subject: Gmail renders the open conversation's subject as <h2 class="hP">.
  let subject = '';
  for (const sel of ['h2.hP', 'h2[data-thread-perm-id]', 'h2[data-legacy-thread-id]']) {
    const el = Array.from(document.querySelectorAll(sel)).find(visible);
    if (el) { subject = clean(el.innerText); break; }
  }

  // Body: every expanded message in the open conversation has a <div class="a3s">.
  // A thread can hold several, the newest one is the last visible one.
  let bodyEl = null;
  for (const sel of ['div.a3s.aiL', 'div.a3s', 'div.ii.gt']) {
    const found = Array.from(document.querySelectorAll(sel)).filter(visible);
    if (found.length) { bodyEl = found[found.length - 1]; break; }
  }
  if (!bodyEl) return { ok: false, error: 'no_email_open' };

  const body = clean(bodyEl.innerText).slice(0, MAX_CHARS);
  if (!body && !subject) return { ok: false, error: 'empty_email' };
  return { ok: true, subject, body };
})();
