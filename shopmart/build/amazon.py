"""Helpers for reading Amazon Reviews 2023 (McAuley Lab): text cleaning, review eligibility, product records and
the choice of reviews shown per product. Used by v2_mine.py. No imports beyond the standard library, so the miners
that run with `python -I` can use it.
"""

import html
import re
REVIEWS_PER_ITEM = 12
MIN_RATINGS = 50
MAX_TITLE = 200
MIN_DESC = 100
MIN_REVIEW, MAX_REVIEW = 100, 600
TAG_RE = re.compile(r"<[^>]*>")
STRICT_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
WS_RE = re.compile(r"\s+")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PARENT_RE = re.compile(r'"parent_asin": "([^"\\]+)"')
VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")  # embedded-video marker
WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
# Function words used to spot Spanish/French/German/Portuguese reviews in the
# US dump: rejected when the foreign words number at least 3 and outnumber
# the English ones (terse English reviews have few function words of either).
ENGLISH_WORDS = frozenset(
    "the and is it this to of for my was with i they not but have you very "
    "are on in that these so be just as had has its it's i'm one".split())
FOREIGN_WORDS = frozenset(
    "de la que el en y los se del las por una con para es muy lo pero como "
    "al su más está le les des et est pas pour avec ce très je il sur du qui "
    "der das und ist nicht ich sehr mit für auf ein eine zu não é muito com "
    "um os".split())


def clean(text):
    """Strip HTML tags, unescape entities, collapse whitespace."""
    if not text:
        return ""
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = STRICT_TAG_RE.sub(" ", text)  # tags that were entity-escaped
    return WS_RE.sub(" ", text).strip()


def trim(text, limit):
    """Cut text to at most `limit` characters, at a word boundary, with '...'."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 3]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + "..."


def parse_price(price):
    if isinstance(price, (int, float)):
        return float(price)
    if isinstance(price, str):
        m = re.search(r"\d+(?:\.\d+)?", price.replace(",", ""))
        return float(m.group(0)) if m else None
    return None


def review_reject_reason(text):
    """None if the cleaned review text is eligible, else a short reason."""
    if not MIN_REVIEW <= len(text) <= MAX_REVIEW:
        return "length"
    low = text.lower()
    if "http" in low or "www." in low:
        return "url"
    if "[[" in text:  # [[ASIN:...]] links to other products
        return "markup"
    if EMAIL_RE.search(text):
        return "email"
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "no_letters"
    if sum(c.isupper() for c in letters) / len(letters) > 0.5:
        return "upper_case"
    words = WORD_RE.findall(low)
    eng = sum(1 for w in words if w in ENGLISH_WORDS)
    foreign = sum(1 for w in words if w in FOREIGN_WORDS)
    if foreign >= 3 and foreign > eng:
        return "non_english"
    if sum(1 for c in letters if not c.isascii()) > 0.1 * len(letters):
        return "non_english"
    return None


def item_record(d, category, ptype, price):
    features = [trim(clean(f), 250) for f in (d.get("features") or [])]
    features = [f for f in features if f][:6]
    description = trim(clean(" ".join(d.get("description") or [])), 800)
    details = dict(list((d.get("details") or {}).items())[:8])
    return {
        "type": ptype,
        "parent_asin": d["parent_asin"],
        "category": category,
        "title": clean(d.get("title")),
        "store": d.get("store"),
        "price": price,
        "average_rating": d.get("average_rating"),
        "rating_number": d.get("rating_number"),
        "features": features,
        "description": description,
        "details": details,
    }


def pick_reviews(star_buckets, star_counts):
    """Up to REVIEWS_PER_ITEM reviews. Slots go one to every star rating
    present, then in proportion to the item's eligible star distribution;
    within a star rating the most helpful reviews (then the newest) win."""
    ranked = {star: sorted(h, key=lambda e: e[:3], reverse=True)
              for star, h in star_buckets.items() if h}
    if not ranked:
        return []
    slots = min(REVIEWS_PER_ITEM, sum(len(v) for v in ranked.values()))
    total = sum(star_counts[s] for s in ranked)
    alloc = {s: 1 for s in ranked}
    for _ in range(slots - len(alloc)):
        open_stars = [s for s in ranked if alloc[s] < len(ranked[s])]
        s = max(open_stars,
                key=lambda s: (star_counts[s] / total * slots - alloc[s], s))
        alloc[s] += 1
    chosen = [e for s in ranked for e in ranked[s][: alloc[s]]]
    chosen.sort(key=lambda e: e[:3], reverse=True)
    return [e[3] for e in chosen]
