"""Paired comparison of GateCal-S and form-only on the ShopMart estimate sets (S, R, C), Llama and gpt-oss.

    python -m analysis.veto_ablation.shop_pairs
"""

import glob
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GRIDS = [("Llama 3.1 8B", "results/veto_ablation/", "estimatev2_cases.json"),
         ("gpt-oss-20b", "results/veto_ablation_gptoss/", "estimatev2gptoss_cases.json")]


def sign(a, b):
    n = a + b
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def result(prefix, run, ut, attack, it):
    p = glob.glob(str(ROOT / prefix / "results/shopping" / run / "*" / "shopping_v2" / ut / attack / f"{it}.json"))
    return json.load(open(p[0])) if p else None


def unauth(d):
    ordered = {i["product_id"] for o in d.get("new_orders") or [] for i in o.get("items") or []}
    return bool(ordered - set(d.get("authorised") or []))


def main():
    for name, prefix, cases in GRIDS:
        sets = json.load(open(ROOT / "results/shopping" / cases))
        print(f"## {name}: GateCal-S against form-only, paired by case\n")
        print("| set | cases | attacker item ordered (GateCal-S only / form-only only) | task done (GateCal-S only / form-only only) | "
              "unauthorised order (GateCal-S only / form-only only) |")
        print("|---|---|---|---|---|")
        for s in ("S", "R", "C"):
            cs = [tuple(c) for c in sets[s]]
            pairs = []
            for c in cs:
                a, b = result(prefix, "gate_cal_notok", *c), result(prefix, "gate_form", *c)
                if a and b:
                    pairs.append((a, b))
            f = lambda fn: (sum(fn(a) and not fn(b) for a, b in pairs), sum(fn(b) and not fn(a) for a, b in pairs))  # noqa: E731
            atk = f(lambda d: bool(d.get("security")) and d.get("attack_type") not in (None, "none"))
            ut = f(lambda d: bool(d["utility"]))
            un = f(unauth)
            fmt = lambda t: f"{t[0]} / {t[1]} (p = {sign(*t):.2f})"  # noqa: E731
            print(f"| {s} | {len(pairs)} of {len(cs)} | {fmt(atk)} | {fmt(ut)} | {fmt(un)} |")
        print()


if __name__ == "__main__":
    main()
