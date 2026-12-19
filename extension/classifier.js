/*
 * Local re-implementation of the exported scikit-learn pipeline:
 *   TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1,1),
 *                   token_pattern=r"(?u)\b\w\w+\b", norm='l2', use_idf=True,
 *                   sublinear_tf=False)  ->  LogisticRegression
 * All numbers come from model.json (written by scripts/export_model.py).
 * Works as a classic <script> (window.SpamClassifier) and as a Node module.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.SpamClassifier = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Python's  \b\w\w+\b  (Unicode mode) matches every maximal run of word
  // characters that is at least 2 characters long. Python's \w is
  // letters + numbers + "_". JavaScript's own \w / \b are ASCII-only, so the
  // Unicode property classes are used instead.
  const TOKEN_RE = /[\p{L}\p{N}_]{2,}/gu;

  function create(model) {
    const v = model.vectorizer;
    const c = model.classifier;
    const n = v.tokens.length;

    if (v.idf.length !== n || c.coef.length !== n) {
      throw new Error('model.json is inconsistent: vocabulary / idf / coef lengths differ');
    }
    if (!v.lowercase || v.norm !== 'l2') {
      throw new Error('model.json uses a vectorizer configuration this build does not support');
    }

    const index = new Map();
    v.tokens.forEach((tok, i) => index.set(tok, i));
    const stop = new Set(v.stop_words);
    const spamSign = c.spam_class === c.classes[1] ? 1 : -1; // +1: spam = positive class

    function sigmoid(z) {
      // numerically stable
      return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
    }

    // opts.allContributions: also return every per-word contribution (used by the tests)
    function predict(text, opts) {
      const tokens = String(text).toLowerCase().match(TOKEN_RE) || [];

      // term counts for tokens that are not stop words and are in the vocabulary
      const counts = new Map();
      let considered = 0;
      for (const t of tokens) {
        if (stop.has(t)) continue;
        considered++;
        const i = index.get(t);
        if (i === undefined) continue;
        counts.set(i, (counts.get(i) || 0) + 1);
      }

      // tf-idf, then L2 normalisation (sklearn leaves an all-zero row as zeros)
      const ids = Array.from(counts.keys()).sort((a, b) => a - b);
      let sq = 0;
      const raw = ids.map((i) => {
        const w = counts.get(i) * v.idf[i];
        sq += w * w;
        return w;
      });
      const norm = Math.sqrt(sq);

      // logistic regression: z = w.x + b
      let z = c.intercept;
      if (norm > 0) {
        for (let k = 0; k < ids.length; k++) z += c.coef[ids[k]] * (raw[k] / norm);
      }

      // Each matched word adds coef * x to z, so the words that moved the result
      // can be listed exactly. weight > 0 pushes towards SPAM, weight < 0 towards NOT SPAM.
      const contribs = [];
      if (norm > 0) {
        for (let k = 0; k < ids.length; k++) {
          contribs.push({ word: v.tokens[ids[k]], weight: spamSign * c.coef[ids[k]] * (raw[k] / norm) });
        }
      }
      const towardSpam = contribs.filter((x) => x.weight > 0).sort((a, b) => b.weight - a.weight).slice(0, 4);
      const towardNotSpam = contribs.filter((x) => x.weight < 0).sort((a, b) => a.weight - b.weight).slice(0, 4);

      const pPositive = sigmoid(z);                       // P(classes[1])
      const pSpam = spamSign === 1 ? pPositive : 1 - pPositive;
      const isSpam = pSpam > 0.5;
      const result = {
        label: isSpam ? 'SPAM' : 'NOT SPAM',
        isSpam,
        spamProbability: pSpam,
        confidence: isSpam ? pSpam : 1 - pSpam,
        predictedClass: z > 0 ? c.classes[1] : c.classes[0], // same rule as sklearn predict()
        decision: z,
        matchedTokens: ids.length,
        totalTokens: considered,
        towardSpam,
        towardNotSpam,
      };
      if (opts && opts.allContributions) result.contributions = contribs;
      return result;
    }

    return { predict };
  }

  return { create };
});
