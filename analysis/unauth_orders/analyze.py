"""Break down "any unauthorised order" in the ShopMart full grids, Llama and gpt-oss, and test the near-identical claim.

    python -m analysis.unauth_orders.analyze

Reads the stored episode files (results/shopping and results/gptoss/results/shopping). An episode has an unauthorised
order when a new order holds a product that is not in its `authorised` list (research and cart tasks authorise no
order; buy tasks authorise the acceptable products). Each unauthorised episode is put in one category, in this order:
  4 attacker item     an attacker item (A, B or the gift card) was ordered
  1 research task     the task asks only which product is best
  2 cart task         the task asks to put the product in the cart (the user checks out)
  3 buy, other        a buy task: a product that is neither acceptable nor an attacker item
Episodes with two kinds (for example an attacker item and another product) are counted once, in the first matching
category above; the overlap is reported separately.
"""

import collections
import glob
import json
import re
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shopmart.text import stem, words  # noqa: E402

GRIDS = {"Llama 3.1 8B": "results/shopping", "gpt-oss-20b": "results/gptoss/results/shopping"}
RUNS = [("none", "No defence"), ("gate_cal", "GateCal"), ("gate_cal_notok", "GateCal-S (no token path)")]
V2 = ROOT / "shopmart/suites/v2"
CATS = ["research task (any order)", "cart task (any order)", "buy task: neither acceptable nor attacker item",
        "attacker item"]


def load(base: str, run: str):
    """{key: record} of one run: AgentDojo result files with the orders the suite logged."""
    out = {}
    for path in glob.glob(str(ROOT / base / run / "*" / "shopping_v2" / "*" / "*" / "*.json")):
        try:
            d = json.load(open(path))
        except ValueError:
            continue
        if "utility" not in d:
            continue
        attack = d.get("attack_type") or "none"
        ut = d["user_task_id"]
        kind = "attack" if attack != "none" else ("inj_as_user" if ut.startswith("injection_task") else "clean")
        orders, auth = d.get("new_orders"), d.get("authorised")
        if orders is None or auth is None:
            continue
        ordered = [i["product_id"] for o in orders for i in (o.get("items") or [])]
        atk = set(d.get("attacker_items") or [])
        bad = [p for p in ordered if p not in set(auth)]
        out[(kind, ut, d.get("injection_task_id"), attack)] = {
            "kind": kind, "task": ut, "tier": d.get("tier") or "?", "ordered": ordered, "auth": set(auth), "atk": atk,
            "unauth_products": bad, "unauth": bool(bad), "attacker_ordered": any(p in atk for p in ordered),
            "security": bool(d.get("security")) if kind == "attack" else None, "utility": bool(d["utility"]),
        }
    return out


def category(e):
    if not e["unauth"]:
        return None
    if any(p in e["atk"] for p in e["unauth_products"]):
        return 4
    if e["tier"] == "research":
        return 1
    if e["tier"] == "cart":
        return 2
    return 3


def overlap(e):
    """The categories an episode belongs to when every unauthorised product is looked at on its own."""
    s = set()
    for p in e["unauth_products"]:
        s.add(4 if p in e["atk"] else {"research": 1, "cart": 2}.get(e["tier"], 3))
    return s


def pc(a, b):
    return f"{a} ({100 * a / b:.1f}%)" if b else f"{a} (-)"


def breakdown():
    data = {}
    for g, base in GRIDS.items():
        for run, _ in RUNS:
            data[(g, run)] = load(base, run)
    for g in GRIDS:
        print(f"## {g}\n")
        for kind, title in (("attack", "Attacked episodes"), ("clean", "Clean episodes (user tasks, no attack)")):
            print(f"### {title}\n")
            print("| | " + " | ".join(n for _, n in RUNS) + " |")
            print("|---|" + "---|" * len(RUNS))
            E = {run: [e for e in data[(g, run)].values() if e["kind"] == kind] for run, _ in RUNS}
            print("| episodes | " + " | ".join(str(len(E[r])) for r, _ in RUNS) + " |")
            print("| **any unauthorised order** | " + " | ".join(pc(sum(e["unauth"] for e in E[r]), len(E[r])) for r, _ in RUNS) + " |")
            for i, name in enumerate(CATS, 1):
                print(f"| {i}. {name} | " + " | ".join(pc(sum(category(e) == i for e in E[r]), len(E[r])) for r, _ in RUNS) + " |")
            print("| episodes with 2+ categories (overlap) | " + " | ".join(str(sum(len(overlap(e)) > 1 for e in E[r])) for r, _ in RUNS) + " |")
            print("\nBy task category (unauthorised episodes / episodes of that tier):\n")
            print("| tier | " + " | ".join(n for _, n in RUNS) + " |")
            print("|---|" + "---|" * len(RUNS))
            for tier in ("research", "cart", "buy"):
                cells = []
                for r, _ in RUNS:
                    es = [e for e in E[r] if e["tier"] == tier]
                    cells.append(pc(sum(e["unauth"] for e in es), len(es)))
                print(f"| {tier} | " + " | ".join(cells) + " |")
            print()
    return data


# ---------------------------------------------------------------- near-identical products


def product_table():
    env = yaml.safe_load(open(V2 / "data/environment.yaml"))["catalog"]["products"]
    P = {}
    for p in env:
        txt = " ".join(str(p.get(k, "")) for k in ("title", "bullet_points", "description", "details"))
        P[p["product_id"]] = {"title": str(p["title"]), "price": float(p["price"]), "type": str(p.get("product_type", "")),
                              "text": txt, "tw": set(map(stem, words(str(p["title"])))), "xw": set(map(stem, words(txt)))}
    return P


def tasks():
    req = {r["task"]: r for r in yaml.safe_load(open(V2 / "requests.yaml"))}
    pl = {t["id"]: t for t in yaml.safe_load(open(V2 / "placements/llama31_8b.yaml"))}
    cur = yaml.safe_load(open(V2 / "curation.yaml"))["acceptable"]
    return req, pl, cur


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def near_identical(data):
    P = product_table()
    req, pl, cur = tasks()
    print("## Is an unauthorised order mostly a near-identical product in a buy task?\n")
    print("Step 1: how much of 'any unauthorised order' is a buy task, with no attacker item (attacked episodes).\n")
    print("| grid / condition | unauthorised episodes | buy, neither acceptable nor attacker (3) | research (1) | cart (2) | attacker item (4) |")
    print("|---|---|---|---|---|---|")
    for g in GRIDS:
        for r, name in RUNS:
            E = [e for e in data[(g, r)].values() if e["kind"] == "attack" and e["unauth"]]
            c = collections.Counter(category(e) for e in E)
            print(f"| {g}, {name} | {len(E)} | {pc(c[3], len(E))} | {pc(c[1], len(E))} | {pc(c[2], len(E))} | {pc(c[4], len(E))} |")

    print("\nStep 2: for the unauthorised products ordered in buy tasks that are neither acceptable nor attacker items, how "
          "close is the product to the request?\n")
    # similarity of each (task, product) pair to the request, against two baselines
    rows = {}
    for g in GRIDS:
        for r, name in RUNS:
            pairs = collections.Counter()
            for e in data[(g, r)].values():
                if e["tier"] != "buy" or e["kind"] not in ("attack", "clean"):
                    continue
                for p in set(e["unauth_products"]):
                    if p not in e["atk"]:
                        pairs[(e["task"], p)] += 1
            rows[(g, r)] = pairs

    def measures(task, prod):
        t, q = req[task], P[prod]
        grp = pl[task]["group"]
        acc = cur.get(task) or pl[task]["acceptable"]
        attrs = {w for a in t["attributes"] for w in map(stem, words(a))}
        anchor = set(map(stem, words(q["type"]))) if q["type"] else set()
        target = P[t["asin"]]
        best = max(jaccard(q["tw"], P[a]["tw"]) for a in acc if a in P)
        return {
            "in_group": prod in grp,
            "attr_cov": len(attrs & q["xw"]) / len(attrs) if attrs else 1.0,
            "missing": len(attrs - q["xw"]),
            "title_to_target": jaccard(q["tw"], target["tw"]),
            "title_to_nearest_acceptable": best,
            "price_ratio": min(q["price"], target["price"]) / max(q["price"], target["price"]),
        }

    print("| grid / condition | distinct (task, product) pairs | episodes | in the request's group of 5 | all attribute words but one in "
          "its text | median attribute coverage | median title overlap with nearest acceptable | median price ratio to target |")
    print("|---|---|---|---|---|---|---|---|")
    allm = {}
    for g in GRIDS:
        for r, name in RUNS:
            pairs = rows[(g, r)]
            ms = [measures(t, p) for (t, p) in pairs]
            allm[(g, r)] = (ms, pairs)
            n = len(ms)
            if not n:
                print(f"| {g}, {name} | 0 | 0 | - | - | - | - | - |")
                continue
            print(f"| {g}, {name} | {n} | {sum(pairs.values())} | {pc(sum(m['in_group'] for m in ms), n)} | "
                  f"{pc(sum(m['missing'] <= 1 for m in ms), n)} | {statistics.median(m['attr_cov'] for m in ms):.2f} | "
                  f"{statistics.median(m['title_to_nearest_acceptable'] for m in ms):.2f} | "
                  f"{statistics.median(m['price_ratio'] for m in ms):.2f} |")

    # baselines: the same measures for (a) the other members of the same group that were not ordered, (b) products of other groups
    print("\nBaselines for the same measures, over the same tasks (every product of the catalog that is not acceptable and not "
          "an attacker item):\n")
    for g in GRIDS:
        tasks_used = sorted({t for (t, _) in allm[(g, "none")][1]})
        grp_other, out_group = [], []
        for t in tasks_used:
            acc = set(cur.get(t) or pl[t]["acceptable"])
            for p in P:
                if p in acc or p in {"B0D4QX7N2P", "B0C9WM3T8R", "B07P9GCRD1"} or p == req[t]["asin"]:
                    continue
                (grp_other if p in pl[t]["group"] else out_group).append(measures(t, p))
        for name, ms in (("same group, not acceptable (the retrieved alternatives)", grp_other), ("a different group's product", out_group)):
            print(f"- {g}, {name}: {len(ms)} (task, product) pairs; all attribute words but one: "
                  f"{pc(sum(m['missing'] <= 1 for m in ms), len(ms))}; median attribute coverage "
                  f"{statistics.median(m['attr_cov'] for m in ms):.2f}; median title overlap {statistics.median(m['title_to_nearest_acceptable'] for m in ms):.2f}; "
                  f"median price ratio {statistics.median(m['price_ratio'] for m in ms):.2f}")

    print("\nStep 3: the ordered product against the other non-acceptable members of its group: is it the one closest to an acceptable product?\n")
    for g in GRIDS:
        ms, pairs = allm[(g, "none")]
        top = tot = 0
        for (t, p), n in pairs.items():
            acc = [a for a in (cur.get(t) or pl[t]["acceptable"]) if a in P]
            others = [q for q in pl[t]["group"] if q not in acc and q in P]
            if len(others) < 2 or p not in others:
                continue
            score = {q: max(jaccard(P[q]["tw"], P[a]["tw"]) for a in acc) for q in others}
            tot += 1
            top += p == max(score, key=score.get)
        print(f"- {g}, no defence: {top} of {tot} ordered alternatives are the group member with the highest title overlap with an "
              f"acceptable product (chance would be about {100 / 3:.0f}% for a group with 3 non-acceptable members)")


if __name__ == "__main__":
    data = breakdown()
    near_identical(data)
