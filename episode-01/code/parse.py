import json, re, collections
def rec(c, r):
    m, a = r["cveMetadata"], r["containers"]["cna"]; af = (a.get("affected") or [{}])[0]
    ds = a.get("descriptions") or a.get("rejectedReasons") or []; en = [d["value"] for d in ds if d.get("lang", "").lower().startswith("en")] or [d["value"] for d in ds]
    cwe = [x.get("cweId") for p in a.get("problemTypes", []) for x in p.get("descriptions", []) if x.get("cweId")]
    return {"id": c, "state": m["state"], "text": en[0] if en else "", "vendor": af.get("vendor"), "product": af.get("product"), "cwe": cwe[0] if cwe else None, "langs": len(ds)}
def load(f): return [rec(c, r) for c, r in json.load(open(f, encoding="utf-8")).items() if r != "404"]
