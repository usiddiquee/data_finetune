"""Check a fine-tuning file before you train.
Usage: python check_data.py train.jsonl text vendor product"""
import collections, json, sys
path, question, *answers = sys.argv[1:]
rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
EMPTY = {"", "n/a", "na", "none", "null", "unknown", "unspecified", "tbd", "-"}
bad = lambda r: any(str(r.get(a) or "").strip().lower() in EMPTY for a in answers)
copies = len(rows) - len({r[question].strip() for r in rows})
pct = lambda n: f"{n:>5}  ({100 * n / len(rows):.0f}%)"
print("rows           ", len(rows))
print("empty answers  ", pct(sum(map(bad, rows))))
print("exact copies   ", pct(copies))
for a in answers:
    print(f"most common {a}:", collections.Counter(str(r.get(a)) for r in rows).most_common(4))
