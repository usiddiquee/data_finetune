"""Scoring rules, fixed before any training."""
import re
SUF = r"\b(incorporated|inc|corp|corporation|company|co|ltd|limited|llc|gmbh|ag|plc|foundation|software foundation)\b\.?"
def n(x): return re.sub(r"[^a-z0-9]", "", re.sub(SUF, "", str(x or "").lower()))
NA = {"", "na", "none", "null", "unknown", "unspecified", "notspecified"}
def empty(x): return n(x) in NA
def vendor_ok(p, g): return not empty(p) and n(p) == n(g)
def product_ok(p, g):
    a, b = n(p), n(g); return not empty(p) and len(a) > 2 and (a == b or a in b or b in a)
