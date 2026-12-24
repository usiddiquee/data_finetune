"""Averages over the runs, plus a paired 95% range for the comparisons the video makes."""
import json, glob, statistics as st, random, os
R = {}
for f in glob.glob("runs/test_*.json"):
    p = os.path.basename(f)[5:-5].split("_"); R.setdefault(("_".join(p[:-2]), p[-1]), {})[int(p[-2])] = json.load(open(f, encoding="utf-8"))
m = lambda r, k: 100 * sum(x[k] for x in r) / len(r)
for c in ("base", "chat", "chat_noend", "alpaca", "alpaca_noend"):
    for a in ("chat", "alpaca"):
        V = R[(c, a)].values(); assert all(len(r) == 300 for r in V)
        print(f"{c:13} asked {a:7}{len(V)} runs | " + " | ".join(f"{n} {st.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})" for n, k in (("right", "v"), ("product", "p"), ("usable", "usable"), ("right+usable", "v_usable"), ("stopped", "stopped")) for v in [[m(r, k) for r in V]]), f"| tokens {st.mean(x['tokens'] for r in V for x in r):.0f}")
def diff(a, b, k):
    A, B = ([st.mean(r[i][k] for r in R[x].values()) for i in range(300)] for x in (a, b)); g = random.Random(0); D = [x - y for x, y in zip(A, B)]
    s = sorted(100 * st.mean(g.choices(D, k=300)) for _ in range(2000)); print(f"  {a} minus {b} {k}: {100*st.mean(D):+.1f}, 95% range {s[50]:+.1f} to {s[1949]:+.1f}")
diff(("alpaca", "alpaca"), ("alpaca_noend", "alpaca"), "v"); diff(("chat", "chat"), ("base", "chat"), "v"); diff(("alpaca", "chat"), ("chat", "chat"), "v"); diff(("alpaca", "alpaca"), ("chat", "chat"), "v"); diff(("chat", "alpaca"), ("chat", "chat"), "v")
