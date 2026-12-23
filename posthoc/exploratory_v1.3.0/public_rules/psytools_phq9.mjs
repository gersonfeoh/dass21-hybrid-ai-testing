// Evaluates psytools 0.6.4 (npm, dist/esm) PHQ-9 on every response vector {0..3}^9.
// Usage: node psytools_phq9.mjs path/to/package out.csv
import fs from 'fs';
const p = await import('file://' + process.argv[2] + '/dist/esm/index.js');
if (process.argv[3] === 'exports') { console.log(Object.keys(p).join(' ')); process.exit(0); }
const agg = new Map();
for (let c = 0; c < 262144; c++) {
  let v = c, tot = 0; const a = {}; let last = 0;
  for (let i = 1; i <= 9; i++) { last = v & 3; a['phq9-' + i] = last; tot += last; v >>= 2; }
  const r = p.evaluate(p.phq9, a);
  if (r.score !== tot) throw new Error('total');
  const k = [tot, last, r.band.id, r.flags.map(f => f.id).join('+') || 'none'].join(',');
  agg.set(k, (agg.get(k) || 0) + 1);
}
fs.writeFileSync(process.argv[3], 'total,item9,band,flags,vectors\n' + [...agg].map(([k, n]) => k + ',' + n).join('\n') + '\n');
