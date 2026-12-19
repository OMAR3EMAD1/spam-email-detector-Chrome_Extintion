#!/usr/bin/env python3
"""
Runs the ORIGINAL scikit-learn objects (the two .pkl files) on a set of texts and
stores their output in tests/expected.json. tests/parity.test.js then checks that
the JavaScript implementation reproduces it.

    python tests/make_expected.py
"""
import json, random, sys, unicodedata
from pathlib import Path
import joblib, numpy as np

ROOT = Path(__file__).resolve().parent.parent
vec = joblib.load(ROOT / "model/tfidf_vectorizer.pkl")
model = joblib.load(ROOT / "model/model.pkl")
spam_class = json.loads((ROOT / "extension/model.json").read_text(encoding="utf-8"))["classifier"]["spam_class"]

HAND_WRITTEN = [
    # SMS-like spam / ham
    "URGENT! You have won a 1000 cash prize. Call 09061701461 now to claim. Reply STOP to opt out",
    "Free entry in 2 a weekly comp to win FA Cup final tkts. Text FA to 87121 now! T&Cs apply 08452810075over18s",
    "ok lar i will come home later, see u there",
    "Sorry, I'll call later. Going to the shop now",
    # email-like
    "Subject: Meeting tomorrow\nHi Sam,\nCan we move the project review to 3pm? I'll send the notes afterwards.\nThanks,\nOmar",
    "Subject: Your account has been suspended\nDear customer, verify your account now at http://secure-login.example.com or it will be closed within 24 hours. Click here to claim your free reward!",
    "Subject: WINNER!! Claim your FREE prize\nYou have been selected. Text WIN to 80082 or visit www.prize-now.example to claim your £500 reward. Urgent, offer ends today. Stop? Reply STOP",
    "Hi team, attached is the quarterly report. Please review it before Friday and send me your comments. Best regards",
    "Your invoice #48213 is attached. The total amount due is $240. Payment is due within 30 days. Thank you for your business.",
    "Limited time offer!!! 50% off all mobile phones. Free delivery. Call now on 0800 123 4567 or text OFFER to 80000",
    # edge cases
    "", " ", "\n\n\t", "a", "I", "the and of to", "THE AND OF TO", "12", "1234567890", "_", "__", "a_b", "x1", "ok",
    "!!!???...", "free", "FREE", "Free!", "free-free_free", "FrEe  fReE",
    "txt txt txt txt txt txt txt txt txt txt", "ok " * 500,
    "café naïve façade résumé", "ÀÉÎÕÜ free prize", "İstanbul free", "ΑΒΓΔ free claim", "Straße free",
    "مرحبا بالعالم free prize", "你好世界 claim your prize", "日本語のテキスト txt", "ﬁnd ﬂight free",
    "emoji 😀 free 🎁 prize 🏆 claim", "𝐟𝐫𝐞𝐞 prize", "２０２４ prize ｆｒｅｅ", "x² free y³",
    "free\u200bprize", "claim\u00a0prize", "line1\r\nfree\r\nprize", "tab\tseparated\ttxt",
    "don't can't won't it's I'll you're", "50% off, 100% free; call 08001234567!", "http://www.example.com/free?prize=1&claim=2",
    "<html><body><p>Free prize</p></body></html>", "&lt;#&gt; ok &amp; free",
    "hello " * 2000 + "free prize claim",
]

# Random texts built from the real vocabulary plus punctuation / unicode noise.
rng = random.Random(1234)
vocab = list(vec.vocabulary_)
stops = sorted(vec.get_stop_words())
noise = ["", " ", "  ", "!", "?", ".", ",", "-", "_", "'", '"', "/", "\n", "\t", "é", "ß", "😀", "中", "٣", "²", "\u00a0", "\u200b", "İ", "Σ", "ǅ"]
def rand_text():
    parts = []
    for _ in range(rng.randint(0, 60)):
        r = rng.random()
        if r < 0.55:
            w = rng.choice(vocab)
        elif r < 0.7:
            w = rng.choice(stops)
        elif r < 0.8:
            w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789_") for _ in range(rng.randint(1, 9)))
        else:
            w = rng.choice(noise)
        if rng.random() < 0.3: w = w.upper()
        elif rng.random() < 0.1: w = w.capitalize()
        parts.append(w)
        parts.append(rng.choice([" ", " ", " ", ", ", ". ", "\n", "-", "_", "", "  "]))
    return "".join(parts)

RANDOM = [rand_text() for _ in range(3000)]
# fully random unicode strings (any BMP + astral code point category)
def rand_unicode():
    s = []
    for _ in range(rng.randint(1, 40)):
        cp = rng.choice([rng.randint(32, 0x24F), rng.randint(0x370, 0x6FF), rng.randint(0x4E00, 0x9FFF), rng.randint(0x1F300, 0x1F64F), rng.randint(0x1D400, 0x1D7FF), rng.randint(0x2000, 0x20FF), rng.randint(0xFF00, 0xFFEF)])
        s.append(chr(cp))
        if rng.random() < 0.3: s.append(" ")
    return "".join(s)
UNICODE = [rand_unicode() for _ in range(1000)]

# Boundary-focused cases: mix words that push towards spam with words that push
# towards ham in random proportions, so many texts land near P(spam) = 0.5.
order = np.argsort(model.coef_[0])
names = vec.get_feature_names_out()
spam_words = [names[i] for i in order[:150]] if spam_class == int(model.classes_[0]) else [names[i] for i in order[-150:]]
ham_words = [names[i] for i in order[-150:]] if spam_class == int(model.classes_[0]) else [names[i] for i in order[:150]]
def rand_mixed():
    k_spam, k_ham, k_other = rng.randint(0, 25), rng.randint(0, 6), rng.randint(0, 10)
    ws = [rng.choice(spam_words) for _ in range(k_spam)] + [rng.choice(ham_words) for _ in range(k_ham)] + [rng.choice(vocab) for _ in range(k_other)]
    rng.shuffle(ws)
    return " ".join(w.upper() if rng.random() < 0.2 else w for w in ws)
MIXED = [rand_mixed() for _ in range(4000)]

texts = HAND_WRITTEN + RANDOM + UNICODE + MIXED
X = vec.transform(texts)
proba = model.predict_proba(X)
pred = model.predict(X)
dec = model.decision_function(X)
cols = [int(c) for c in model.classes_]
spam_col = cols.index(spam_class)

cases = []
for i, t in enumerate(texts):
    cases.append({
        "text": t,
        "predicted_class": int(pred[i]),
        "p_spam": float(proba[i, spam_col]),
        "decision": float(dec[i]),
        "nnz": int(X[i].nnz),
    })
(ROOT / "tests/expected.json").write_text(json.dumps({"sklearn": __import__("sklearn").__version__, "cases": cases}, ensure_ascii=False), encoding="utf-8")
n_spam = sum(1 for c in cases if c["predicted_class"] == spam_class)
near = sum(1 for c in cases if 0.4 < c["p_spam"] < 0.6)
print(f"cases with 0.4 < P(spam) < 0.6: {near}")
print(f"{len(cases)} cases written ({len(HAND_WRITTEN)} hand-written, {len(RANDOM)} random vocab mix, {len(UNICODE)} random unicode, {len(MIXED)} boundary mix); "
      f"{n_spam} predicted spam, {sum(1 for c in cases if c['nnz']==0)} with no known words")
