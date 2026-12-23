import json, glob, statistics as st, random
R = {}
for f in glob.glob("runs/test_*.json"): _, c, s = f.replace("\\", "/").split("/")[-1][:-5].split("_"); R.setdefault(c, {})[int(s)] = json.load(open(f))
m = lambda r, k: 100 * sum(x[k] for x in r) / len(r)
for c in ("base", "raw", "rawsmall", "clean", "repaired"):
    if c in R: print(f"{c:9}", len(R[c]), "runs |", " | ".join(f"{k} {st.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})" for k in ("v", "p", "gave_up", "json") for v in [[m(r, k) for r in R[c].values()]]))
def diff(a, b, k):
    A = [st.mean(r[i][k] for r in R[a].values()) for i in range(300)]; B = [st.mean(r[i][k] for r in R[b].values()) for i in range(300)]; g = random.Random(0); D = [x - y for x, y in zip(A, B)]
    s = sorted(100 * st.mean(g.choices(D, k=300)) for _ in range(2000)); print(f"  {a} minus {b}, {k}: {100*st.mean(D):+.1f} points, 95% range {s[50]:+.1f} to {s[1949]:+.1f}")
for k in ("v", "p"):
    for a, b in (("raw", "base"), ("clean", "base"), ("clean", "rawsmall"), ("clean", "raw"), ("repaired", "clean")):
        if a in R and b in R: diff(a, b, k)
for k in ("v", "p"): diff("repaired", "base", k)
