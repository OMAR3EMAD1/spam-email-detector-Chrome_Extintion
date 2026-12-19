# Spam Email Detector (Chrome extension for Gmail)

Classifies the Gmail message you have open as **SPAM** or **NOT SPAM**, with a confidence percentage.
It reuses your existing scikit-learn model (TF-IDF + Logistic Regression) and runs **entirely in the browser**:
no Flask/FastAPI, no server, no network requests, nothing stored. The model was **not** retrained.

```
spam-email-detector/
├── extension/                 <- load THIS folder in Chrome
│   ├── manifest.json          Manifest V3, permissions: activeTab + scripting only
│   ├── popup.html / .css / .js  the UI (light + dark, keyboard accessible)
│   ├── fonts/                 Archivo (SIL Open Font License), bundled so nothing loads from the internet
│   ├── content.js             reads the open Gmail message (injected only when you click the button)
│   ├── classifier.js          TF-IDF + logistic regression in plain JavaScript
│   ├── model.json             vocabulary, IDF values, coefficients, intercept (exported from your .pkl files)
│   └── icons/
├── model/                     your original model.pkl and tfidf_vectorizer.pkl
├── scripts/export_model.py    .pkl -> model.json
├── tests/                     Python-vs-JavaScript parity test + end-to-end browser test
└── README.md
```

## Read this first: two facts about your model

1. **Label meaning is reversed from the usual convention.** In your model, class `0` = SPAM and class `1` = NOT SPAM
   (the strongest class-0 words are `txt, claim, free, prize, urgent`). `export_model.py` detects this by scoring
   obvious spam/ham probe messages and writes it to `model.json` (`spam_class: 0`). The extension uses it, so results are right.
2. **The model was trained on short SMS messages, not emails** (its vocabulary has tokens like `lor`, `150p`, `txt`).
   The extension reproduces the model faithfully, but the model itself is weak on classic *email* spam.
   Checked with a few emails written for this purpose (small sample, not a benchmark):

   | Email text | P(spam) | Shown as |
   |---|---|---|
   | Phishing: "verify your identity or your account will be suspended" | 21% | NOT SPAM (wrong) |
   | "Dear friend, I am a barrister ... transfer 8.5 million dollars" | 14% | NOT SPAM (wrong) |
   | Online pharmacy: "cheap meds, no prescription, 70% discount" | 20% | NOT SPAM (wrong) |
   | Normal work email | 4% | NOT SPAM (right) |
   | SMS-style prize message ("Text WIN to 80082 to claim your free prize") | 99% | SPAM (right) |

   If you want it to work on real email spam, the model has to be retrained on an email dataset
   (for example Enron-Spam or SpamAssassin). That was out of scope because you asked to keep the existing model, but the
   export/JS pipeline here works unchanged for a retrained TF-IDF + logistic regression pair
   (re-run `scripts/export_model.py`).

## Installation

1. Open Chrome and go to `chrome://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select the **`extension/`** folder.
4. Click the puzzle-piece icon in the toolbar and pin **Spam Email Detector**.

## Usage

1. Open Gmail (`https://mail.google.com`) and click an email so its content is shown.
2. Click the extension icon, then **Check Email**.
3. You get:
   * the subject of the email that was checked (so you can see the right message was read),
   * **SPAM** or **NOT SPAM** and the confidence,
   * a meter showing where the email sits between "Not spam" and "Spam" (the tick in the middle is the 50% decision line),
   * the words in the email that pushed the result each way. These are exact: each word's contribution comes straight from the
     model's coefficients and adds up to the model's decision value,
   * a "Close call" note when the confidence is below 70%, and a warning when the model recognised fewer than 5 words.
   On a tab that is not Gmail, the button becomes **Open Gmail**.

For a conversation with several expanded messages, the newest expanded message is analysed.
The extension never reads your inbox list and does nothing until you press the button.

## How it works

`content.js` returns `subject + body` text → lowercase → tokens matching Python's `\b\w\w+\b`
→ drop scikit-learn's 318 English stop words → count words in the 7,431-word vocabulary → multiply by IDF
→ L2 normalise → `z = w·x + b` → `P = sigmoid(z)`. Exactly the saved vectorizer configuration:
`lowercase=True, stop_words='english', ngram_range=(1,1), token_pattern=(?u)\b\w\w+\b, norm='l2',
use_idf=True, smooth_idf=True, sublinear_tf=False, strip_accents=None, max_features=None`.
JavaScript's own `\w`/`\b` are ASCII-only, so the tokenizer uses Unicode classes `[\p{L}\p{N}_]{2,}` to match Python.

## Re-exporting the model

Use the same scikit-learn version the files were saved with (1.6.1).

```bash
pip install scikit-learn==1.6.1 joblib numpy
python scripts/export_model.py --model model/model.pkl --vectorizer model/tfidf_vectorizer.pkl --out extension/model.json
```

The script refuses to export (instead of exporting something wrong) if the vocabulary size and coefficient count differ,
or if the vectorizer uses a setting the JavaScript code does not implement (for example n-grams or `strip_accents`).
`.pkl` files can run code when loaded: only export files you created yourself.

## Testing guide

### A. Automated tests (what was run for this build)

```bash
# 1. Original Python pipeline -> reference answers for 8,055 texts
python tests/make_expected.py
# 2. JavaScript implementation vs those answers (needs Node 18+)
node tests/parity.test.js
# 3. Real extension in Chromium on a mock Gmail page (needs: npm i playwright)
python tests/e2e_expected.py && node tests/e2e_extension.js
```

Results of this build:

* **Parity:** 8,055 texts (hand-written SMS/email texts, edge cases such as empty/stop-word-only/emoji/Arabic/Chinese,
  3,000 random vocabulary mixes, 1,000 random Unicode strings, 4,000 boundary cases of which 537 have 0.4 < P(spam) < 0.6;
  2,506 are classified SPAM). **0 label differences**, 0 differences in recognised-word counts,
  max probability difference 4.4e-16.
* **Word explanation:** for all 8,055 texts, the per-word contributions plus the intercept equal the Python decision value exactly.
* **Browser:** the real extension loaded in Chromium and driven through the real popup on a mock Gmail page:
  SPAM/NOT SPAM, confidence and meter position match Python to within rounding (e.g. shown 66.3% vs Python 66.312%), newest message in a
  thread is chosen, hidden elements are ignored, the close-call and few-words notes appear, the empty-inbox and non-Gmail states
  are clear, the popup stays under Chrome's 600px height limit (tallest state 581px) with no horizontal overflow, the bundled font loads,
  and no localStorage/sessionStorage/IndexedDB is used. Screenshots of every state were reviewed in light and dark mode.

### B. Manual test in real Gmail (not done in this build, please do this)

The mock page uses Gmail's markup as I know it. Gmail's real markup can differ and changes over time, and the build
environment cannot sign in to Gmail, so this step is yours:

1. Send yourself two emails:
   * SPAM-like: subject `WINNER!! Claim your FREE prize`, body `You have been selected as a winner of a 1000 cash prize. Text WIN to 80082 or call 09061701461 now to claim your free reward. Urgent! Reply STOP to opt out.` → expect **SPAM** (about 99%).
   * Normal: subject `Meeting tomorrow`, body `Hi Sam, can we move the project review to 3pm? I will send the notes afterwards and then come by your desk later. Thanks`  → expect **NOT SPAM** (about 95%).
2. Open each one, click the icon, **Check Email**, and confirm the result.
3. Open a long conversation and confirm the newest message is the one checked.
4. In the Gmail inbox list (no email open) click **Check Email** → expect the "No open email found" message.
5. On a non-Gmail tab → expect "This tab is not Gmail".
6. Privacy check: right-click the popup → **Inspect** → **Network** tab, click **Check Email**. There must be no request to any website.
7. Optional exact comparison: for the same text, `python -c "import joblib;v=joblib.load('model/tfidf_vectorizer.pkl');m=joblib.load('model/model.pkl');print(m.predict_proba(v.transform(['<subject>\n<body>'])))"`.
   Remember column 0 is the SPAM probability. Text pasted from Gmail may differ slightly (signatures, footers), so compare using the exact text.

If step 2 reports "No open email found" in real Gmail, Gmail's markup differs from what `content.js` expects:
open DevTools on the Gmail tab, inspect the message body, and add its class to the `div.a3s...` selector list in `content.js`
(subject selector: `h2.hP`).

## Design notes

* Single typeface, Archivo (variable, bundled in `extension/fonts/`, license in `Archivo-OFL.txt`). The verdict uses its extra-wide
  weight 800; everything else is normal width.
* The airmail-style edge at the top is the only decoration. Colours follow the airmail blue/red; green and red are used only for
  the verdict, the meter zones and the word highlights.
* Light and dark mode follow the system setting. Motion is limited to the meter pin moving to its result and respects "reduce motion".
* Text-based copy only; error messages say what happened and what to do.

## Privacy and permissions

* Permissions: `activeTab` and `scripting` only. No host permissions, no `storage`, no `tabs`, no network permissions.
  `activeTab` gives access to the current tab only after you click the toolbar icon.
* The email text lives only in memory in the open popup; it is never stored, logged or sent anywhere.
* The email is only read as text (`innerText`) and processed as data; it is never executed or inserted into a page as HTML.
* `model.json` is loaded from inside the extension package.
