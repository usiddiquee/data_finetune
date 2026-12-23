import json, random, re, os, glob, shutil, hashlib, collections, pandas as pd
from parse import load; from norm import empty, SUF
R = random.Random(7); tok = lambda t: set(re.findall(r"[a-z0-9]+", t.lower()))
K = {v["cveID"]: v for v in json.load(open("kev.json", encoding="utf-8"))["vulnerabilities"]}
# ---- test: CVE text in, CISA's label as the answer
T = [t for t in load("cve_kev.json") if t["state"] == "PUBLISHED" and len(t["text"].split()) >= 12]; R.shuffle(T); cnt = collections.Counter(); S = []; seen = set()
for t in T:
    k = K[t["id"]]; v, p = k["vendorProject"], k["product"]
    if "multiple" in p.lower() or cnt[v] >= 4 or t["text"] in seen: continue
    cnt[v] += 1; seen.add(t["text"]); S.append({"id": t["id"], "text": t["text"], "vendor": v, "product": p})
dev, test = S[:60], S[60:360]
# ---- raw pool, minus anything close to a test or dev text
W = [tok(s["text"]) for s in dev + test]; near = lambda t: any(len(t & w) / max(1, len(t | w)) > .6 for w in W)
P = load("cve_pool.json"); R.shuffle(P); P2 = [p for p in P if not near(tok(p["text"]))]
A = P2[:1500]; f = lambda x: x if x else "n/a"
row = lambda p, **k: {"id": p["id"], "text": p["text"], "vendor": f(p["vendor"]), "product": f(p["product"]), **k}
# ---- cleaning, step by step, on the same 1,500 rows
log = [("raw", len(A))]; B = [p for p in A if p["state"] == "PUBLISHED"]; log.append(("drop cancelled", len(B)))
miss = [p for p in B if empty(p["vendor"]) or empty(p["product"])]; B = [p for p in B if not (empty(p["vendor"]) or empty(p["product"]))]; log.append(("drop missing labels", len(B)))
B = [p for p in B if 12 <= len(p["text"].split()) <= 250]; log.append(("drop too short/long", len(B)))
from dpk_fdedup.transform_python import Fdedup
D = os.path.expanduser("~/dataset-series/run_ep01"); shutil.rmtree(D, ignore_errors=True); os.makedirs(D + "/in")
pd.DataFrame([{"contents": p["text"], "int_id_column": i} for i, p in enumerate(B)]).to_parquet(D + "/in/a.parquet")
Fdedup(input_folder=D + "/in", output_folder=D + "/out", contents_column="contents", document_id_column="int_id_column", num_permutations=112, num_bands=14, num_minhashes_per_band=8, operation_mode="filter_duplicates").transform()
keep = set(pd.concat([pd.read_parquet(x) for x in glob.glob(D + "/out/cleaned/**/*.parquet", recursive=True)]).int_id_column); B = [p for i, p in enumerate(B) if i in keep]; log.append(("drop near copies", len(B)))
strip = lambda v: re.sub(r"[\s,]+$", "", re.sub(r",?\s*" + SUF + r"\s*$", "", v.strip(), flags=re.I)).strip() or v.strip()
sp = collections.defaultdict(collections.Counter)
for p in B: sp[strip(p["vendor"]).lower()][strip(p["vendor"])] += 1
ch = 0; BB = []
for p in B:
    v = sp[strip(p["vendor"]).lower()].most_common(1)[0][0]; ch += v != p["vendor"]; BB.append(row({**p, "vendor": v}))
log.append((f"unify vendor names ({ch} changed)", len(BB)))
AA = [row(p) for p in A]; small = R.sample(AA, len(BB))
for name, x in dict(test=test, dev=dev, train_raw=AA, train_rawsmall=small, train_clean=BB, to_repair=[row(p) for p in miss]).items():
    open(name + ".jsonl", "w", encoding="utf-8").write("\n".join(json.dumps(r, ensure_ascii=False) for r in x))
print("== test", len(test), "dev", len(dev), "vendors", len({t["vendor"] for t in test}), "| pool rows dropped as too close to test:", len(P) - len(P2)); [print("==", *l) for l in log]
print("== raw rows with n/a vendor or product:", sum(empty(r["vendor"]) or empty(r["product"]) for r in AA), "| to repair", len(miss))
print("== answerable: vendor named in test text", sum(t["vendor"].lower() in t["text"].lower() for t in test)); print("== test sha256", hashlib.sha256(open("test.jsonl", "rb").read()).hexdigest()[:16])
for t in test[:4]: print("==  ", t["vendor"], "|", t["product"], "|", t["text"][:140].replace("\n", " "))
