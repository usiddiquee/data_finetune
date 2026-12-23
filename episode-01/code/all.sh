cd "$(dirname "$0")"; P=${PYTHON:-python}
[ "$(sha256sum test.jsonl | cut -c1-16)" = fe8a5a56a642c571 ] || { echo "TEST SET CHANGED"; exit 1; }
[ -f runs/test_base_0.json ] || $P train.py base 0 test 2>&1 | grep -E "^== |Error"
for s in 1 2 3; do for c in raw rawsmall clean repaired; do [ -f runs/test_${c}_$s.json ] || $P train.py $c $s test 2>&1 | grep -E "^== |Error"; done; done
