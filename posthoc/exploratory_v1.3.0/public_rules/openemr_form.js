'use strict';
// Runs OpenEMR 8.0.0 interface/forms/phq9/phq9_javasrc.js unmodified with a stub DOM and
// reads the summary shown while the form is filled in, for each total score 0..27.
// Usage: node openemr_form.js path/to/phq9_javasrc.js out.csv
const fs = require('fs'), vm = require('vm');
const el = () => ({ appendChild() {}, remove() {}, options: [{}, {}, {}, {}, {}], parentNode: { appendChild() {} }, innerText: '' });
const texts = [];
const doc = { createElement: el, getElementById: el, createTextNode: t => { texts.push(t); return {}; }, my_form: { difficulty: el() } };
const src = fs.readFileSync(process.argv[2], 'utf8'); const out = ['total,summary'];
for (let s = 0; s <= 27; s++) {
  texts.length = 0;
  vm.runInNewContext('var phq9_score = 0;' + src + ';update_score("undef", ' + s + ');', { document: doc, xl: t => t, create_q10() {}, Number });
  const t = texts.find(x => x.startsWith(s + ' - ')); out.push(s + ',' + t.slice((s + ' - ').length).trim());
}
fs.writeFileSync(process.argv[3], out.join('\n') + '\n');
