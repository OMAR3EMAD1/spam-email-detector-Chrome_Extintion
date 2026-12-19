// End-to-end test: loads the real extension in Chromium, serves a mock Gmail page
// at the real URL https://mail.google.com/ (intercepted, no network) and drives
// the real popup. Needs:  npm i playwright   (and a Chromium install)
//   node tests/e2e_extension.js
//
// What is different from real use: Chrome only grants "activeTab" when a person
// clicks the toolbar icon, which automation cannot do. The test therefore copies
// the extension with an extra host permission for mail.google.com and makes the
// popup page look at the Gmail tab. Everything else (content.js injection, model
// loading, inference, UI) is the shipped code.
const fs = require('fs'), os = require('os'), path = require('path'), crypto = require('crypto');
const { chromium } = require('playwright');

const ROOT = path.join(__dirname, '..');
const emails = JSON.parse(fs.readFileSync(path.join(__dirname, 'mock_emails.json'), 'utf8'));
const expected = JSON.parse(fs.readFileSync(path.join(__dirname, 'e2e_expected.json'), 'utf8'));
const SHOTS = process.env.SHOTS_DIR || os.tmpdir();

function gmailHtml({ subject, paragraphs, extraBefore = '', extraAfter = '', empty = false }) {
  const msg = (ps, hidden) => `
    <div class="h7"><div class="adn ads" data-message-id="#msg-a:r1">
      <div class="gs"><div class="ii gt"><div class="a3s aiL ${hidden ? 'x' : ''}" ${hidden ? 'style="display:none"' : ''}>
        <div dir="ltr">${ps.map((p) => `<div>${p}</div>`).join('<br>')}</div>
      </div></div></div></div></div>`;
  if (empty) return `<!doctype html><title>Inbox (3) - me@gmail.com - Gmail</title><body>
    <div role="main"><table><tr class="zA"><td><span class="bog">Some subject</span> <span class="y2">snippet text free</span></td></tr></table></div></body>`;
  return `<!doctype html><title>${subject} - me@gmail.com - Gmail</title><body>
    <div role="main"><h2 class="hP">${subject}</h2>
    ${extraBefore}${msg(paragraphs)}${extraAfter}</div></body>`;
}

(async () => {
  // test copy of the extension with one extra host permission (see header comment)
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ext-'));
  fs.cpSync(path.join(ROOT, 'extension'), tmp, { recursive: true });
  const mf = JSON.parse(fs.readFileSync(path.join(tmp, 'manifest.json'), 'utf8'));
  mf.host_permissions = ['https://mail.google.com/*'];
  // fixed key -> known extension id (the extension has no service worker to read it from)
  const { publicKey } = crypto.generateKeyPairSync('rsa', { modulusLength: 2048 });
  const der = publicKey.export({ type: 'spki', format: 'der' });
  mf.key = der.toString('base64');
  const extId = [...crypto.createHash('sha256').update(der).digest().subarray(0, 16)]
    .map((b) => String.fromCharCode(97 + (b >> 4)) + String.fromCharCode(97 + (b & 15))).join('');
  fs.writeFileSync(path.join(tmp, 'manifest.json'), JSON.stringify(mf));

  const ctx = await chromium.launchPersistentContext(fs.mkdtempSync(path.join(os.tmpdir(), 'prof-')), {
    channel: 'chromium', headless: true,
    args: [`--disable-extensions-except=${tmp}`, `--load-extension=${tmp}`, '--disable-background-networking'],
  });
  console.log('extension id', extId, '| shipped manifest permissions:', JSON.stringify(JSON.parse(fs.readFileSync(path.join(ROOT, 'extension/manifest.json'), 'utf8')).permissions));

  let current = null; // html served for mail.google.com
  await ctx.route('https://mail.google.com/**', (r) => r.fulfill({ contentType: 'text/html', body: current }));
  await ctx.route('https://example.org/**', (r) => r.fulfill({ contentType: 'text/html', body: '<title>x</title><p>not gmail</p>' }));

  const failures = [];
  const check = (name, cond, extra = '') => { console.log((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : '')); if (!cond) failures.push(name); };

  async function runPopup(url, html, shot, { clickCheck = true } = {}) {
    current = html;
    const gmail = await ctx.newPage();
    await gmail.goto(url);
    const popup = await ctx.newPage();
    // popup normally sees "the active tab"; here the active tab is the popup tab itself, so point the query at the page under test
    await popup.addInitScript((u) => {
      const orig = chrome.tabs.query.bind(chrome.tabs);
      chrome.tabs.query = () => orig({ url: u });
    }, new URL(url).origin + '/*');
    await popup.setViewportSize({ width: 360, height: 700 });
    await popup.goto(`chrome-extension://${extId}/popup.html`);
    await popup.waitForFunction(() => !document.getElementById('action').disabled);
    const out = {
      hint: await popup.locator('#hint').textContent(),
      button: await popup.locator('#action-label').textContent(),
      font: await popup.evaluate(async () => { await document.fonts.ready; return document.fonts.check('800 20px Archivo'); }),
    };
    if (shot && !clickCheck) await snap(popup, shot + '-idle');
    if (clickCheck) {
      await popup.click('#action');
      await popup.waitForFunction(() => {
        const b = document.getElementById('action');
        return !b.classList.contains('loading') && (!document.getElementById('result').hidden || !document.getElementById('error').hidden);
      }, null, { timeout: 10000 });
      await popup.waitForTimeout(600); // let the pin finish moving
      Object.assign(out, {
        result: await popup.locator('#result').isVisible(),
        error: await popup.locator('#error').isVisible(),
        verdict: await popup.locator('#verdict').textContent(),
        conf: await popup.locator('#confidence').textContent(),
        note: (await popup.locator('#note').isVisible()) ? await popup.locator('#note').textContent() : '',
        errText: await popup.locator('#error').textContent(),
        pinLeft: await popup.locator('#pin').evaluate((e) => e.style.left),
        meterNow: await popup.locator('#meter').getAttribute('aria-valuenow'),
        subject: await popup.locator('#subject').textContent(),
        chips: await popup.locator('.chips li').allTextContents(),
        overflowX: await popup.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth),
        height: await popup.evaluate(() => Math.ceil(document.body.getBoundingClientRect().height)),
      });
      if (shot) { await snap(popup, shot); }
    }
    await gmail.close(); await popup.close();
    return out;
  }
  async function snap(page, name) {
    for (const scheme of ['light', 'dark']) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.screenshot({ path: path.join(SHOTS, `${name}-${scheme}.png`), clip: { x: 0, y: 0, width: 360, height: await page.evaluate(() => document.body.getBoundingClientRect().height) } });
    }
    await page.emulateMedia({ colorScheme: 'light' });
  }

  const URL_OPEN = 'https://mail.google.com/mail/u/0/#inbox/FMfcgzGxyz';
  for (const e of emails) {
    const o = await runPopup(URL_OPEN, gmailHtml(e), `result-${e.name}`);
    const exp = expected[e.name];
    const shownConf = parseFloat(o.conf);
    const expConf = (exp.label === 'SPAM' ? exp.p_spam : 1 - exp.p_spam) * 100;
    check(`${e.name}: label matches Python (${exp.label})`, o.result && o.verdict === exp.label, `shown=${o.verdict}`);
    check(`${e.name}: confidence matches Python`, Math.abs(shownConf - expConf) < 0.051, `shown=${o.conf} python=${expConf.toFixed(3)}%`);
    if (e.expect) check(`${e.name}: expected ${e.expect}`, o.verdict === e.expect);
    check(`${e.name}: meter + subject shown`, Math.abs(parseFloat(o.pinLeft) - exp.p_spam * 100) < 0.01 && o.subject === e.subject, `pin=${o.pinLeft} subject="${o.subject}"`);
    check(`${e.name}: shows word evidence`, o.chips.length > 0, o.chips.join(', '));
    check(`${e.name}: font loaded, no overflow, fits Chrome's 600px popup limit`, o.font && !o.overflowX && o.height <= 600 && o.button === 'Check email', `height=${o.height}px`);
  }

  // conversation with two expanded messages: the newest (last) one must be analysed
  {
    const spam = emails[0], ham = emails[1];
    const older = `<div class="h7"><div class="adn ads"><div class="gs"><div class="ii gt"><div class="a3s aiL">${ham.paragraphs.map((p) => `<div>${p}</div>`).join('')}</div></div></div></div>`;
    const o = await runPopup(URL_OPEN, gmailHtml({ subject: spam.subject, paragraphs: spam.paragraphs, extraBefore: older }));
    check('thread: analyses the newest expanded message', o.verdict === 'SPAM', `shown=${o.verdict}`);
  }
  // hidden (display:none) message must be ignored
  {
    const spam = emails[0], ham = emails[1];
    const hidden = `<div class="a3s aiL" style="display:none"><div>${spam.paragraphs.join(' ')}</div></div>`;
    const o = await runPopup(URL_OPEN, gmailHtml({ subject: ham.subject, paragraphs: ham.paragraphs, extraAfter: hidden }));
    check('hidden elements are ignored', o.verdict === 'NOT SPAM', `shown=${o.verdict}`);
  }
  // very short email -> "few words recognised" note; promo -> close call note
  {
    const o = await runPopup(URL_OPEN, gmailHtml({ subject: 'Hi', paragraphs: ['Hello there'] }), 'few-words');
    check('very short email shows the low-evidence note', /little to go on|none of the words/.test(o.note), o.note);
    const o2 = await runPopup(URL_OPEN, gmailHtml(emails[2]));
    check('borderline email shows the close-call note', /Close call/.test(o2.note), `${o2.conf} ${o2.note}`);
  }
  // inbox list, no email open
  {
    const o = await runPopup('https://mail.google.com/mail/u/0/#inbox', gmailHtml({ empty: true }), 'error-no-email');
    check('inbox list view -> clear error', o.error && !o.result && /No email is open/.test(o.errText), o.errText);
  }
  // not gmail
  {
    const idle = await runPopup('https://example.org/', '', 'not-gmail', { clickCheck: false });
    check('non-Gmail tab: hint explains and button offers "Open Gmail"', /isn't Gmail/.test(idle.hint) && idle.button === 'Open Gmail', `${idle.button} | ${idle.hint}`);
  }
  // nothing was stored by the extension
  {
    const p = await ctx.newPage();
    await p.goto(`chrome-extension://${extId}/popup.html`);
    const stored = await p.evaluate(async () => ({ ls: localStorage.length, ss: sessionStorage.length, dbs: (await indexedDB.databases()).length }));
    check('no localStorage / sessionStorage / IndexedDB used', stored.ls === 0 && stored.ss === 0 && stored.dbs === 0, JSON.stringify(stored));
  }

  await ctx.close();
  console.log(failures.length ? `\n${failures.length} FAILED` : '\nALL E2E CHECKS PASSED');
  process.exit(failures.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
