import collections, re, random; from parse import load
P = load("cve_pool.json"); n = len(P); na = lambda x: not x or x.strip().lower() in ("n/a", "unspecified", "unknown", "-", "")
pc = lambda k: f"{k} ({100*k/n:.1f}%)"
print("records", n, "rejected", pc(sum(p["state"] != "PUBLISHED" for p in P)))
Q = [p for p in P if p["state"] == "PUBLISHED"]
print("vendor missing", pc(sum(na(p["vendor"]) for p in Q)), "product missing", pc(sum(na(p["product"]) for p in Q)), "no cwe", pc(sum(not p["cwe"] for p in Q)))
c = collections.Counter(re.sub(r"\s+", " ", p["text"]).strip() for p in P); print("exact duplicate texts", pc(sum(v - 1 for v in c.values()))); print([(v, t[:110]) for t, v in c.most_common(5) if v > 1])
w = [len(p["text"].split()) for p in Q]; print("words <12:", pc(sum(x < 12 for x in w)), ">250:", pc(sum(x > 250 for x in w)), "html/markdown", pc(sum(bool(re.search(r"<[a-z]+[ >/]|```|\*\*", p["text"])) for p in Q)))
v = collections.defaultdict(set)
for p in Q:
    if not na(p["vendor"]): v[re.sub(r"[^a-z0-9]", "", re.sub(r"\b(inc|corp|corporation|ltd|llc|foundation|software|project|systems)\b\.?", "", p["vendor"].lower()))].add(p["vendor"])
print("vendors spelled several ways:", [sorted(s) for s in v.values() if len(s) > 1][:12])
print("vendor equals product:", pc(sum(bool(p["vendor"]) and p["vendor"] == p["product"] and not na(p["vendor"]) for p in Q)))
random.seed(1)
for p in random.sample(Q, 6): print("-", p["id"], "|", p["vendor"], "|", p["product"], "|", p["cwe"], "|", p["text"][:170].replace("\n", " "))
