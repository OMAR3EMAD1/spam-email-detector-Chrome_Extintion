// Compares the JavaScript classifier with the output of the original Python
// pipeline (tests/expected.json, produced by tests/make_expected.py).
//   node tests/parity.test.js
const fs = require('fs');
const path = require('path');
const SpamClassifier = require('../extension/classifier.js');

const model = JSON.parse(fs.readFileSync(path.join(__dirname, '../extension/model.json'), 'utf8'));
const expected = JSON.parse(fs.readFileSync(path.join(__dirname, 'expected.json'), 'utf8'));
const clf = SpamClassifier.create(model);
const spamClass = model.classifier.spam_class;

let labelMismatch = 0, nnzMismatch = 0, maxProbDiff = 0, maxDecDiff = 0, maxContribDiff = 0;
const bad = [];
for (const c of expected.cases) {
  const r = clf.predict(c.text, { allContributions: true });
  // the per-word contributions plus the intercept must add up to the model's decision value
  maxContribDiff = Math.max(maxContribDiff, Math.abs(r.contributions.reduce((a, x) => a + x.weight, 0) * (model.classifier.spam_class === model.classifier.classes[1] ? 1 : -1) + model.classifier.intercept - c.decision));
  const jsSpam = r.predictedClass === spamClass;
  const pySpam = c.predicted_class === spamClass;
  const dp = Math.abs(r.spamProbability - c.p_spam);
  const dd = Math.abs(r.decision - c.decision);
  maxProbDiff = Math.max(maxProbDiff, dp);
  maxDecDiff = Math.max(maxDecDiff, dd);
  if (r.matchedTokens !== c.nnz) nnzMismatch++;
  if (jsSpam !== pySpam || r.isSpam !== pySpam) { labelMismatch++; if (bad.length < 5) bad.push([c.text.slice(0, 80), c.p_spam, r.spamProbability]); }
  else if (dp > 1e-9 && bad.length < 5) bad.push([c.text.slice(0, 80), c.p_spam, r.spamProbability]);
}
console.log(`cases: ${expected.cases.length}  (sklearn ${expected.sklearn})`);
console.log(`label mismatches:            ${labelMismatch}`);
console.log(`known-word-count mismatches: ${nnzMismatch}`);
console.log(`max |P(spam) diff|:          ${maxProbDiff.toExponential(2)}`);
console.log(`max |decision diff|:         ${maxDecDiff.toExponential(2)}`);
console.log(`max |sum(word contributions) + intercept - decision|: ${maxContribDiff.toExponential(2)}`);
if (bad.length) console.log('examples:', bad);
const ok = labelMismatch === 0 && nnzMismatch === 0 && maxProbDiff < 1e-9 && maxDecDiff < 1e-9 && maxContribDiff < 1e-9;
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
