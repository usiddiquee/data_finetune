"""Random public CVE records (training pool) + the records behind CISA's list (test pool). Resumable."""
import json, random, sys, time, collections, requests, threading
from concurrent.futures import ThreadPoolExecutor
B = "https://raw.githubusercontent.com/CVEProject/cvelistV5/main/cves"; L = threading.local(); T0 = time.time(); LIMIT = 85
def get(c):
    if time.time() - T0 > LIMIT: return c, None
    y, n = c.split("-")[1:]; s = getattr(L, "s", None) or requests.Session(); L.s = s
    try:
        r = s.get(f"{B}/{y}/{n[:-3]}xxx/{c}.json", timeout=15)
        return c, r.json() if r.status_code == 200 else ("404" if r.status_code == 404 else None)
    except Exception: return c, None
def run(ids, f):
    try: done = json.load(open(f, encoding="utf-8"))
    except FileNotFoundError: done = {}
    todo = [i for i in ids if i not in done]
    with ThreadPoolExecutor(24) as p:
        for c, r in p.map(get, todo):
            if r is not None: done[c] = r
    json.dump(done, open(f, "w", encoding="utf-8")); print(f, "records", sum(v != "404" for v in done.values()), "404", sum(v == "404" for v in done.values()), "left", sum(i not in done for i in ids))
kev = [v["cveID"] for v in json.load(open("kev.json", encoding="utf-8"))["vulnerabilities"]]
if sys.argv[1] == "test": run(kev, "cve_kev.json")
else:
    random.seed(42); mx = {2016: 9900, 2017: 18000, 2018: 20000, 2019: 20000, 2020: 28000, 2021: 45000, 2022: 47000, 2023: 50000, 2024: 55000, 2025: 60000}
    ks = set(kev); ids = []
    while len(ids) < 6000:
        y = random.choice(list(mx)); c = f"CVE-{y}-{random.randint(1, mx[y]):04d}"
        if c not in ks and c not in ids: ids.append(c)
    run(ids, "cve_pool.json")
