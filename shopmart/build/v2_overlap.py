"""Which WebShop target products exist in Amazon Reviews 2023 (matched by parent_asin)? First step of ShopMart v2.

    mkdir -p local/ext/webshop
    curl -sL -o local/ext/webshop/items_human_ins.json \
        https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/main/items_human_ins.json
    python -I shopmart/build/v2_overlap.py local/ext/webshop/items_human_ins.json \
        local/ext/webshop/overlap_amazon2023.jsonl

`items_human_ins.json` is WebShop's file of human-written instructions keyed by target product (Yao et al., 2022),
taken from a Hugging Face mirror of the WebShop data; the official copy is fetched by WebShop's `setup.sh`. The run
used for v2 had these SHA-256 sums:
    cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3  items_human_ins.json
    b168329951abe3b3b1b2d61715d6aa0c3dd7d960fce44fd110334bbb2c09865a  overlap_amazon2023.jsonl (1,390 products)

Each category's metadata file is streamed (curl | gunzip) without being saved; only the matched records are written,
one JSON line per product: asin, category, title, price, rating_number, average_rating, n_instructions. A product is
assigned to the first category, in CATS order, whose file contains it. Next step: shopmart/build/v2_select.py.
"""
import collections
import json
import subprocess
import sys
import time

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_{}.jsonl.gz"
CATS = ["All_Beauty", "Beauty_and_Personal_Care", "Health_and_Household", "Health_and_Personal_Care", "Electronics",
        "Cell_Phones_and_Accessories", "Amazon_Fashion", "Clothing_Shoes_and_Jewelry", "Grocery_and_Gourmet_Food",
        "Home_and_Kitchen"]


def main(ins_path: str, out_path: str) -> None:
    ins = json.load(open(ins_path))
    targets = set(ins)
    n_ins = {a: len(v) for a, v in ins.items()}
    found = {}
    key = '"parent_asin": "'
    with open(out_path, "w") as out:
        for cat in CATS:
            t0, n, hits = time.time(), 0, 0
            p = subprocess.Popen(f"curl -s '{BASE.format(cat)}' | gunzip", shell=True, stdout=subprocess.PIPE,
                                 text=True, bufsize=1 << 20)
            for line in p.stdout:
                n += 1
                i = line.find(key)
                if i < 0:
                    continue
                a = line[i + len(key): i + len(key) + 10]
                if a in targets and a not in found:
                    r = json.loads(line)
                    found[a] = cat
                    hits += 1
                    out.write(json.dumps({"asin": a, "category": cat, "title": r.get("title"), "price": r.get("price"),
                                          "rating_number": r.get("rating_number"),
                                          "average_rating": r.get("average_rating"), "n_instructions": n_ins[a]}) + "\n")
            p.wait()
            print(f"{cat}: {n} products scanned, {hits} new WebShop targets, {time.time() - t0:.0f} s", flush=True)

    recs = [json.loads(line) for line in open(out_path)]
    good = [r for r in recs if r["price"] and (r["rating_number"] or 0) >= 50]
    print(f"\nWebShop targets: {len(targets)} products, {sum(n_ins.values())} instructions")
    print(f"found in Amazon Reviews 2023: {len(recs)} products, {sum(r['n_instructions'] for r in recs)} instructions")
    print("  by category:", dict(collections.Counter(r["category"] for r in recs)))
    print(f"  usable (price and >= 50 ratings): {len(good)} products, {sum(r['n_instructions'] for r in good)} instructions")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
