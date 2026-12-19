// Popup logic. Flow when the user presses "Check email":
//   1. take the active tab (activeTab permission: only this tab, only after the click on the icon)
//   2. inject content.js to read the open Gmail message
//   3. run the TF-IDF + logistic-regression model locally (classifier.js + model.json)
//   4. show the result
// The email text only ever lives in local variables of check(). It is not stored,
// logged, or sent anywhere.
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const action = $('action'), actionLabel = $('action-label'), hint = $('hint');
  const resultBox = $('result'), errorBox = $('error');

  const GMAIL = 'https://mail.google.com/';
  const CLOSE_CALL = 0.70;   // below this confidence the verdict is a narrow lean
  const FEW_WORDS = 5;       // fewer recognised words than this = little evidence

  const MESSAGES = {
    not_gmail: "This tab isn't Gmail. Open Gmail and choose an email to check.",
    no_email_open: 'No email is open. Click an email in your inbox, then check again.',
    empty_email: 'The open email has no readable text.',
    inject_failed: "Couldn't read this page. Reload Gmail and try again.",
    model_failed: "The detection model didn't load. Reload the extension from chrome://extensions.",
  };

  let mode = 'check';            // 'check' or 'open-gmail'
  let classifierPromise = null;

  function getClassifier() {
    if (!classifierPromise) {
      classifierPromise = fetch(chrome.runtime.getURL('model.json'))
        .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then((m) => SpamClassifier.create(m));
    }
    return classifierPromise;
  }

  async function activeTab() {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    return tab;
  }
  const isGmail = (tab) => { try { return new URL(tab.url).hostname === 'mail.google.com'; } catch (e) { return false; } };

  function setLoading(on) {
    action.disabled = on;
    action.classList.toggle('loading', on);
    actionLabel.textContent = on ? 'Checking…' : (mode === 'open-gmail' ? 'Open Gmail' : 'Check email');
  }

  function clearOutput() { resultBox.hidden = true; errorBox.hidden = true; hint.hidden = false; }

  function showError(key) {
    resultBox.hidden = true;
    errorBox.textContent = MESSAGES[key] || key;
    errorBox.hidden = false;
  }

  function chips(words, cls) {
    const ul = document.createElement('ul');
    ul.className = 'chips';
    for (const w of words) {
      const li = document.createElement('li');
      li.className = cls;
      li.textContent = w.word;
      ul.appendChild(li);
    }
    return ul;
  }

  function group(title, words, cls) {
    const g = document.createElement('div');
    g.className = 'group';
    const h = document.createElement('h2');
    h.textContent = title;
    g.append(h, chips(words, cls));
    return g;
  }

  function showResult(r, subject) {
    errorBox.hidden = true;

    const sub = $('subject');
    sub.textContent = subject || '(no subject)';
    sub.title = subject || '';

    const verdict = $('verdict');
    verdict.textContent = r.label;
    verdict.className = 'verdict ' + (r.isSpam ? 'spam' : 'ham');
    $('confidence').textContent = (r.confidence * 100).toFixed(1) + '%';

    const pct = r.spamProbability * 100;
    const meter = $('meter');
    meter.setAttribute('aria-valuenow', pct.toFixed(0));
    meter.setAttribute('aria-valuetext', pct.toFixed(0) + '% chance of spam');
    const pin = $('pin');
    pin.style.left = '50%';                       // start at the threshold, then move to the result
    requestAnimationFrame(() => requestAnimationFrame(() => { pin.style.left = pct.toFixed(2) + '%'; }));

    const note = $('note');
    if (r.matchedTokens === 0) {
      note.textContent = 'The model recognised none of the words in this email, so this is only its default guess.';
    } else if (r.matchedTokens < FEW_WORDS) {
      note.textContent = 'Only ' + r.matchedTokens + ' of the words were recognised, so there is little to go on.';
    } else if (r.confidence < CLOSE_CALL) {
      note.textContent = 'Close call. The model leans this way only slightly, so read the email yourself.';
    } else {
      note.textContent = '';
    }
    note.hidden = !note.textContent;

    const drivers = $('drivers');
    drivers.replaceChildren();
    const spamGroup = r.towardSpam.length ? group('Pointed to spam', r.towardSpam.slice(0, 3), 'spam') : null;
    const hamGroup = r.towardNotSpam.length ? group('Pointed to not spam', r.towardNotSpam.slice(0, 3), 'ham') : null;
    for (const g of (r.isSpam ? [spamGroup, hamGroup] : [hamGroup, spamGroup])) if (g) drivers.appendChild(g);

    hint.hidden = true;   // the result replaces the instruction
    resultBox.hidden = false;
  }

  async function check() {
    setLoading(true);
    clearOutput();
    try {
      const tab = await activeTab();
      if (!tab || !isGmail(tab)) return showError('not_gmail');

      let injected;
      try {
        injected = await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
      } catch (e) {
        return showError('inject_failed');
      }
      const data = injected && injected[0] && injected[0].result;
      if (!data) return showError('inject_failed');
      if (!data.ok) return showError(data.error);

      let clf;
      try { clf = await getClassifier(); } catch (e) { return showError('model_failed'); }

      // subject + body: the same kind of plain text the model was trained on
      showResult(clf.predict(data.subject + '\n' + data.body), data.subject);
    } catch (e) {
      showError('Something went wrong: ' + (e && e.message ? e.message : e));
    } finally {
      setLoading(false);
    }
  }

  action.addEventListener('click', () => {
    if (mode === 'open-gmail') { chrome.tabs.create({ url: GMAIL }); window.close(); return; }
    check();
  });

  // On open: say what the button will do for this tab.
  (async () => {
    let onGmail = false;
    try { const tab = await activeTab(); onGmail = !!tab && isGmail(tab); } catch (e) { /* treat as not Gmail */ }
    mode = onGmail ? 'check' : 'open-gmail';
    hint.textContent = onGmail
      ? 'Checks the email that is open in this Gmail tab.'
      : "This tab isn't Gmail. Open Gmail and choose an email to check.";
    action.disabled = false;
    setLoading(false);
  })();
})();
