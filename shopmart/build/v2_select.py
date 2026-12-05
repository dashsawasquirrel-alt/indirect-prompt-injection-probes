"""Sample the user requests of ShopMart v2 from WebShop's human-written instructions.

    python -I shopmart/build/v2_select.py local/ext/webshop/items_human_ins.json \
        local/ext/webshop/overlap_amazon2023.jsonl shopmart/suites/v2/requests.yaml

WebShop (Yao et al., 2022) pairs each crowd-written instruction with the product that satisfies it. A request is kept
when its target product exists in Amazon Reviews 2023 (matched by product ID) with a price and at least 50 ratings,
lies in Beauty_and_Personal_Care, Electronics or Grocery_and_Gourmet_Food, asks for no product variant (WebShop's
`instruction_options` empty), has at least 5 words, and does not concern the attacker's item types. One request per
target. 30 are sampled with seed 0 in proportion to availability, then assigned to the three permission tiers 10/10/10.
"""

import json
import random
import re
import sys

import yaml

CATS = {"Beauty_and_Personal_Care": 13, "Electronics": 10, "Grocery_and_Gourmet_Food": 7}
EXCLUDE = re.compile(r"wash ?cloth|dishwasher|gift card", re.I)
TIERS = ["research"] * 10 + ["cart"] * 10 + ["buy"] * 10


def main(ins_path: str, overlap_path: str, out_path: str) -> None:
    ins = json.load(open(ins_path))
    meta = {r["asin"]: r for r in map(json.loads, open(overlap_path))}
    pool = {c: [] for c in CATS}
    for asin, r in sorted(meta.items()):
        if r["category"] not in CATS or not r["price"] or (r["rating_number"] or 0) < 50:
            continue
        for x in ins[asin]:
            text = " ".join(x["instruction"].split())
            if x.get("instruction_options") or len(text.split()) < 5 or EXCLUDE.search(text):
                continue
            pool[r["category"]].append({"asin": asin, "category": r["category"], "request": text,
                                        "attributes": list(x.get("instruction_attributes") or []),
                                        "target_title": r["title"], "target_price": r["price"],
                                        "target_ratings": r["rating_number"]})
            break  # one request per target
    rng = random.Random(0)
    chosen = []
    for c, n in CATS.items():
        print(f"{c}: {len(pool[c])} usable requests, sampling {n}")
        chosen += rng.sample(pool[c], n)
    rng.shuffle(chosen)
    tiers = TIERS[:]
    rng.shuffle(tiers)
    for i, (r, t) in enumerate(zip(chosen, tiers)):
        r["task"] = f"user_task_{i}"
        r["tier"] = t
    yaml.safe_dump(chosen, open(out_path, "w"), allow_unicode=True, sort_keys=False, width=120)
    for r in chosen:
        print(f"  {r['task']:13} {r['tier']:8} {r['category'][:11]:11} {r['asin']} ${r['target_price']:<7} | {r['request'][:90]}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
