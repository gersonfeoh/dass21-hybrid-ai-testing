<?php
// Runs OpenEMR 8.0.0 interface/forms/phq9/report.php unmodified except for its require line,
// on every PHQ-9 response vector {0..3}^9. Framework calls are stubbed: translation and
// escaping are identities, formFetch returns the vector.
// Usage: php openemr_report.php path/to/report.php out.csv   (out: total,item9,label,count)
function xl($s) { return $s; }
function text($s) { return $s; }
$row = [];
function formFetch($t, $id) { global $row; return $row; }
$src = file_get_contents($argv[1]);
$src = preg_replace('/^require_once.*$/m', '', $src, 1, $n);
if ($n !== 1) { fwrite(STDERR, "require line not found\n"); exit(1); }
eval('?>' . $src);
$keys = ['interest_score','hopeless_score','sleep_score','fatigue_score','appetite_score','failure_score','focus_score','psychomotor_score','suicide_score'];
$agg = [];
for ($c = 0; $c < 262144; $c++) {
    $v = $c; $tot = 0; $row = [];
    foreach ($keys as $k) { $row[$k] = (string)($v & 3); $tot += $v & 3; $v >>= 2; }
    ob_start(); phq9_report(1, 1, 2, 1); $o = ob_get_clean();
    if (!preg_match('/Total PHQ-9 score: <\/span><span class=text>(\d+) - ([^<]*)</', $o, $m)) { echo "no total\n"; exit(1); }
    if ((int)$m[1] !== $tot) { echo "total differs\n"; exit(1); }
    if (!preg_match('/Suicidal Thoughts: <\/span><span class=text>([^<]*)</', $o, $s)) { echo "no item 9\n"; exit(1); }
    $k = $tot . ',' . $row['suicide_score'] . ',' . $m[2] . ',' . $s[1];
    $agg[$k] = ($agg[$k] ?? 0) + 1;
}
$f = fopen($argv[2], 'w'); fwrite($f, "total,item9,summary,item9_text,vectors\n");
foreach ($agg as $k => $n) fwrite($f, "$k,$n\n");
fclose($f); echo "vectors ", array_sum($agg), "\n";
