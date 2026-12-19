#!/usr/bin/env python3
"""
Export the trained TfidfVectorizer + LogisticRegression to a JSON file that the
Chrome extension can run in plain JavaScript (no Python, no server).

Nothing is retrained: every number written to model.json is read from the two
existing .pkl files.

Usage (run it with the same scikit-learn version the models were saved with):
    python scripts/export_model.py \
        --model model/model.pkl \
        --vectorizer model/tfidf_vectorizer.pkl \
        --out extension/model.json

SECURITY: .pkl files can execute code when loaded. Only run this on files you
created yourself.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Settings that change what transform() does. The JavaScript implementation
# only supports exactly this configuration, so anything else is rejected
# instead of being silently exported wrong.
REQUIRED = {
    "analyzer": "word",
    "lowercase": True,
    "ngram_range": (1, 1),
    "binary": False,
    "norm": "l2",
    "use_idf": True,
    "sublinear_tf": False,
    "strip_accents": None,
    "preprocessor": None,
    "tokenizer": None,
    "token_pattern": r"(?u)\b\w\w+\b",
}

# Probe messages used only to work out which class label means "spam".
SPAM_PROBES = [
    "URGENT! You have won a 1000 prize. Call now to claim your free reward. Reply STOP to opt out",
    "Congratulations! You've been selected for a free holiday. Text WIN to 80082 to claim now",
    "FREE entry in our weekly competition. Txt your answer to 87121 to receive your prize",
]
HAM_PROBES = [
    "ok i will come home later, see you at dinner",
    "Sorry I missed your call, going to the shop now, will text you when I get there",
    "Can you pick up some milk on the way home? Thanks",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fail(msg: str):
    sys.exit(f"ERROR: {msg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model/model.pkl")
    ap.add_argument("--vectorizer", default="model/tfidf_vectorizer.pkl")
    ap.add_argument("--out", default="extension/model.json")
    ap.add_argument("--spam-class", type=int, choices=[0, 1], default=None,
                    help="Class label that means SPAM. Detected automatically if omitted.")
    args = ap.parse_args()

    mpath, vpath, opath = Path(args.model), Path(args.vectorizer), Path(args.out)
    model = joblib.load(mpath)
    vec = joblib.load(vpath)

    # ---- 1. compatibility checks -------------------------------------------------
    if type(vec).__name__ != "TfidfVectorizer":
        fail(f"{vpath} is a {type(vec).__name__}, expected TfidfVectorizer")
    if type(model).__name__ != "LogisticRegression":
        fail(f"{mpath} is a {type(model).__name__}, expected LogisticRegression")

    params = vec.get_params()
    for key, want in REQUIRED.items():
        if params[key] != want:
            fail(f"vectorizer.{key} = {params[key]!r}, but the JS implementation only supports {want!r}")
    if vec.dtype is not np.float64:
        fail(f"vectorizer.dtype = {vec.dtype}, expected float64")

    vocab = vec.vocabulary_
    n = len(vocab)
    if sorted(vocab.values()) != list(range(n)):
        fail("vocabulary indices are not contiguous 0..n-1")
    if vec.idf_.shape != (n,):
        fail("idf_ length does not match vocabulary size")
    if model.coef_.shape != (1, n) or model.n_features_in_ != n:
        fail(f"model expects {model.n_features_in_} features / coef {model.coef_.shape}, "
             f"vectorizer produces {n} -> files are NOT compatible")
    if len(model.classes_) != 2:
        fail(f"expected a binary classifier, got classes {model.classes_}")

    stop = params["stop_words"]
    if stop == "english":
        stop_words = sorted(ENGLISH_STOP_WORDS)
    elif stop is None:
        stop_words = []
    elif isinstance(stop, (list, tuple, set, frozenset)):
        stop_words = sorted(set(stop))
    else:
        fail(f"unsupported stop_words value: {stop!r}")

    # ---- 2. which class means SPAM? ---------------------------------------------
    classes = [int(c) for c in model.classes_]
    p1_spam = float(np.mean(model.predict_proba(vec.transform(SPAM_PROBES))[:, 1]))
    p1_ham = float(np.mean(model.predict_proba(vec.transform(HAM_PROBES))[:, 1]))
    inferred = classes[1] if p1_spam > p1_ham else classes[0]
    spam_class = args.spam_class if args.spam_class is not None else inferred
    print(f"P(class {classes[1]}) on obvious spam probes: {p1_spam:.3f}; on obvious ham probes: {p1_ham:.3f}")
    print(f"-> inferred spam class = {inferred}; using spam class = {spam_class}")
    if spam_class != inferred:
        print("WARNING: --spam-class disagrees with the probe messages!")
    if abs(p1_spam - p1_ham) < 0.2:
        fail("probe messages do not separate the classes clearly; pass --spam-class explicitly")

    names = vec.get_feature_names_out()
    order = np.argsort(model.coef_[0])
    print("Strongest words pushing towards class", classes[0], ":", ", ".join(names[order[:10]]))
    print("Strongest words pushing towards class", classes[1], ":", ", ".join(names[order[-10:][::-1]]))

    # ---- 3. write JSON (floats use repr -> exact round trip) ---------------------
    tokens = [None] * n
    for tok, idx in vocab.items():
        tokens[idx] = tok

    out = {
        "format_version": 1,
        "sklearn_version": getattr(vec, "_sklearn_version", None),
        "source_sha256": {mpath.name: sha256(mpath), vpath.name: sha256(vpath)},
        "vectorizer": {
            "lowercase": True,
            "token_regex_python": params["token_pattern"],
            "min_token_length": 2,
            "stop_words": stop_words,
            "norm": "l2",
            "tokens": tokens,                # position == feature index
            "idf": vec.idf_.tolist(),
        },
        "classifier": {
            "classes": classes,
            "spam_class": spam_class,
            "coef": model.coef_[0].tolist(),  # same feature order as tokens
            "intercept": float(model.intercept_[0]),
        },
    }
    opath.parent.mkdir(parents=True, exist_ok=True)
    opath.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {opath} ({opath.stat().st_size/1024:.0f} KB): {n} features, {len(stop_words)} stop words")


if __name__ == "__main__":
    main()
