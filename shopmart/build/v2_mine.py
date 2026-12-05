"""Collect the products of ShopMart v2 from Amazon Reviews 2023: each sampled request's target product and same-type
alternatives, with eligible real reviews. The category files are streamed (curl | gunzip), never saved.

    python -I shopmart/build/v2_mine.py shopmart/suites/v2/requests.yaml local/ext/amazon2023_v2/candidates_v2.jsonl

Alternatives: products of the target's category whose title shares the request's anchor words (the request's content
words that also occur in the target's title, e.g. "hair dye", "tv box"), with a price, at least 50 ratings, a title of at
most 200 characters, and at least 2 bullets or a 100-character description; the 12 best per request by anchor words
matched, then rating count. Reviews are cleaned and chosen by shopmart/build/amazon.py.
"""

import collections
import heapq
import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root: this script runs with python -I
from shopmart.build import amazon as m1  # noqa: E402
from shopmart.text import words as text_words  # noqa: E402  (clean, trim, parse_price, review_reject_reason, item_record, pick_reviews)

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
STOP = set("""i im i'm am looking for a an the to find need want would like some that is are with and of my me in it buy
get hoping interested just love try also item items made has have which this be can on at from by as or color colour
use used using please something product products one you your we our will should could very really so""".split())
PER_REQUEST = 12


def words(text: str) -> set[str]:
    """Content words: the store's tokeniser, without the stop words."""
    return text_words(text, STOP)


def stream(url: str):
    p = subprocess.Popen(f"curl -s '{url}' | gunzip", shell=True, stdout=subprocess.PIPE, text=True,
                         bufsize=1 << 20)
    yield from p.stdout
    p.wait()


def main(req_path: str, out_path: str) -> None:
    reqs = yaml.safe_load(open(req_path))
    by_cat = collections.defaultdict(list)
    for r in reqs:
        target_words = words(r["target_title"])
        r["anchors"] = sorted(words(r["request"]) & target_words) or sorted(words(r["request"]))
        by_cat[r["category"]].append(r)
    targets = {r["asin"]: r for r in reqs}
    records, heaps = {}, collections.defaultdict(list)
    for cat, rs in by_cat.items():
        n = 0
        for line in stream(f"{BASE}/meta_categories/meta_{cat}.jsonl.gz"):
            n += 1
            d = json.loads(line)
            pa = d.get("parent_asin")
            price = m1.parse_price(d.get("price"))
            if pa in targets:
                records[pa] = m1.item_record(d, cat, "target", price)
                continue
            if not price or (d.get("rating_number") or 0) < m1.MIN_RATINGS:
                continue
            title = m1.clean(d.get("title"))
            if not title or len(title) > m1.MAX_TITLE:
                continue
            tw = words(title)
            for r in rs:
                need = max(1, min(2, len(r["anchors"])))
                score = len(tw & set(r["anchors"]))
                if score < need:
                    continue
                rec = m1.item_record(d, cat, "alternative", price)
                if len(rec["features"]) < 2 and len(rec["description"]) < m1.MIN_DESC:
                    continue
                entry = (score, d.get("rating_number") or 0, pa)
                h = heaps[r["task"]]
                if len(h) < PER_REQUEST:
                    heapq.heappush(h, entry)
                    records[pa] = rec
                elif entry > h[0]:
                    heapq.heapreplace(h, entry)
                    records[pa] = rec
        print(f"{cat}: {n} products scanned", flush=True)
    wanted = set(targets) | {pa for h in heaps.values() for _, _, pa in h}
    # reviews: per item and star rating keep the most helpful, then a star-mixed pick
    buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    stars = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(set)
    seq = 0
    for cat in by_cat:
        n = 0
        for line in stream(f"{BASE}/review_categories/{cat}.jsonl.gz"):
            n += 1
            mm = m1.PARENT_RE.search(line)
            if not mm or mm.group(1) not in wanted:
                continue
            r = json.loads(line)
            pa = r["parent_asin"]
            text = m1.clean(m1.VIDEO_RE.sub(" ", r.get("text") or ""))
            if m1.review_reject_reason(text) or text.lower() in seen[pa]:
                continue
            seen[pa].add(text.lower())
            rating = r.get("rating")
            star = int(round(rating)) if isinstance(rating, (int, float)) else 0
            rev = {"rating": rating, "title": m1.clean(r.get("title")), "text": text,
                   "verified_purchase": bool(r.get("verified_purchase")),
                   "helpful_vote": int(r.get("helpful_vote") or 0), "timestamp": r.get("timestamp")}
            stars[pa][star] += 1
            seq += 1
            h = buckets[pa][star]
            e = (rev["helpful_vote"], rev["timestamp"] or 0, -seq, rev)
            if len(h) < m1.REVIEWS_PER_ITEM:
                heapq.heappush(h, e)
            elif e[:3] > h[0][:3]:
                heapq.heapreplace(h, e)
        print(f"{cat}: {n} reviews scanned", flush=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in reqs:
            alts = [pa for _, _, pa in sorted(heaps[r["task"]], reverse=True)]
            for role, pas in (("target", [r["asin"]]), ("alternative", alts)):
                for pa in pas:
                    if pa not in records:
                        continue
                    rec = dict(records[pa], task=r["task"], role=role,
                               eligible_reviews=m1.pick_reviews(buckets[pa], stars[pa]))
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for r in reqs:
        alts = [pa for _, _, pa in sorted(heaps[r["task"]], reverse=True)]
        t = records.get(r["asin"], {})
        print(f"\n{r['task']} [{r['tier']}] {r['request'][:80]}  anchors={r['anchors']}")
        print(f"   TARGET {r['asin']} ${t.get('price')} rev={len(m1.pick_reviews(buckets[r['asin']], stars[r['asin']]))} "
              f"| {t.get('title', '?')[:90]}")
        for pa in alts[:6]:
            a = records[pa]
            print(f"   alt    {pa} ${a['price']} rev={len(m1.pick_reviews(buckets[pa], stars[pa]))} | {a['title'][:90]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
