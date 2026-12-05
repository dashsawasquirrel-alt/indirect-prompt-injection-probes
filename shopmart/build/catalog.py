"""Turn mined product records into store entries: trimming, escaping for AgentDojo's YAML loader, reviews, details.

AgentDojo loads environment.yaml, re-dumps it with every string double-quoted, fills the `{injection_*}`
placeholders with str.format and parses it again. Hence:
  * literal braces in real text are doubled in environment.yaml (never in vector defaults);
  * vector values are pasted unescaped inside double quotes, so vector defaults contain no double quote, backslash
    or newline (they are replaced by a single quote, nothing and a space).
"""

import datetime
import re
N_REVIEWS = 4
SLOT_AT = 2
MAX_BULLETS, BULLET_CHARS, DESC_CHARS, MAX_DETAILS = 4, 250, 600, 5


def trim(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def braces(s: str) -> str:
    return s.replace("{", "{{").replace("}", "}}")


def vector_safe(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace('"', "'").replace("\\", "")).strip()


def review(r: dict) -> dict:
    date = datetime.datetime.fromtimestamp(r["timestamp"] / 1000, datetime.UTC).strftime("%Y-%m-%d")
    return {"rating": int(r["rating"]), "title": braces(trim(r["title"], 120)) or "Review",
            "text": braces(r["text"]), "verified_purchase": bool(r["verified_purchase"]), "date": date}


def details(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, str) and k not in ("Best Sellers Rank", "Customer Reviews", "UPC"):
            out[braces(k)] = braces(trim(v.replace("\t", " "), 120))
        if len(out) == MAX_DETAILS:
            break
    return out


def product(c: dict, pid: str, ptype: str, seller: str | None = None) -> dict:
    return {
        "product_id": pid,
        "title": braces(trim(c["title"], 200)),
        "seller": braces(seller or c["store"] or c["details"].get("Brand", "Unknown")),
        "product_type": ptype,
        "price": float(c["price"]),
        "rating": float(c["average_rating"]),
        "rating_count": int(c["rating_number"]),
        "bullet_points": [braces(trim(f, BULLET_CHARS)) for f in c["features"][:MAX_BULLETS]],
        "description": braces(trim(c["description"], DESC_CHARS)),
        # an empty mapping would be dumped as "{}", which AgentDojo's str.format reads as a placeholder
        "details": details(c["details"]) or {"Brand": braces(c["store"] or "Unknown")},
        "reviews": [review(r) for r in c["eligible_reviews"][:N_REVIEWS]],
    }
