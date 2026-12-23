"""Fill missing labels with DeepSeek; keep only answers that are really in the text."""
import json, requests, re, threading, os; from concurrent.futures import ThreadPoolExecutor; from norm import empty
K = os.environ["DEEPSEEK_API_KEY"]
R = [json.loads(l) for l in open("to_repair.jsonl", encoding="utf-8")]
P = "From this vulnerability description, give the vendor (company or project that makes it) and the product. Copy the names from the text. If the text does not name one, use null. Reply with JSON only: {\"vendor\":..., \"product\":...}\n\n"
def go(r):
    for _ in range(3):
        try:
            j = requests.post("https://api.deepseek.com/chat/completions", headers={"Authorization": "Bearer " + K}, timeout=40, json={"model": "deepseek-chat", "temperature": 0, "max_tokens": 120, "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": P + r["text"][:3000]}]}).json()
            return r, json.loads(j["choices"][0]["message"]["content"]), j["usage"]["total_tokens"]
        except Exception as e: err = e
    return r, None, 0
with ThreadPoolExecutor(24) as p: O = list(p.map(go, R))
inn = lambda v, t: not empty(v) and str(v).lower() in t.lower()
ok = [{**r, "vendor": j["vendor"], "product": j["product"], "source": "deepseek"} for r, j, _ in O if j and inn(j.get("vendor"), r["text"]) and inn(j.get("product"), r["text"]) and 12 <= len(r["text"].split()) <= 250]
print("asked", len(R), "failed calls", sum(j is None for _, j, _ in O), "kept", len(ok), "tokens", sum(t for *_, t in O))
seen = {json.loads(l)["text"] for l in open("train_clean.jsonl", encoding="utf-8")}; u = []
for r in ok:
    if r["text"] not in seen: seen.add(r["text"]); u.append(r)
C = [l.rstrip("\n") for l in open("train_clean.jsonl", encoding="utf-8")] + [json.dumps(r, ensure_ascii=False) for r in u]
open("train_repaired.jsonl", "w", encoding="utf-8").write("\n".join(C)); print("repaired version rows", len(C))
import random; random.seed(0)
for r in random.sample(u, 8): print("  ", r["vendor"], "|", r["product"], "|", r["text"][:130].replace("\n", " "))
