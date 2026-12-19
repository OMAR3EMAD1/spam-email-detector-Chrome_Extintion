#!/usr/bin/env python3
"""Reference answers from the original scikit-learn pipeline for tests/mock_emails.json."""
import json
from pathlib import Path
import joblib
ROOT = Path(__file__).resolve().parent.parent
vec = joblib.load(ROOT / "model/tfidf_vectorizer.pkl"); model = joblib.load(ROOT / "model/model.pkl")
spam_class = json.loads((ROOT / "extension/model.json").read_text())["classifier"]["spam_class"]
emails = json.loads((ROOT / "tests/mock_emails.json").read_text())
cols = [int(c) for c in model.classes_]
out = {}
for e in emails:
    text = e["subject"] + "\n" + "\n".join(e["paragraphs"])
    p = model.predict_proba(vec.transform([text]))[0][cols.index(spam_class)]
    out[e["name"]] = {"p_spam": float(p), "label": "SPAM" if p > 0.5 else "NOT SPAM"}
(ROOT / "tests/e2e_expected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
