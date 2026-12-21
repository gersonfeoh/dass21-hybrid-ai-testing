set -e
cd /home/user/rev/tool
date -u
for s in phq9 phq9_max epds epds_max phq9gad7 phq9gad7_max; do
  [ -f exp/$s/obligations.json ] || python harness.py mutants specs/$s.json exp/$s
done
python h6_budget.py 3
for s in phq9 phq9_max epds epds_max phq9gad7 phq9gad7_max; do
  echo "== $s"; date -u
  python harness.py batch specs/$s.json exp/$s B1,B2,A1p,A3p,B3,LSR,LSLZ 1 30 3
done
date -u; echo ALL_DONE
