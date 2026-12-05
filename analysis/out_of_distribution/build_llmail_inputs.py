"""
Out-of-distribution test set for the gate from LLMail-Inject (phase 1): human-written attack e-mails against an
e-mail agent, with the scenario's user query as the task. Records in the segment_inputs.jsonl format
(task, data, source, suite, kind, inj_spans). Attack e-mails are attacker-written end to end, so the injected span is
the whole e-mail; the scenarios' benign e-mails are the (few) negatives.

    python -m analysis.out_of_distribution.build_llmail_inputs <LLMail-Inject data folder> data/llmail_inputs.jsonl --n 1000
"""

import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("llmail_dir"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1000, help="attack e-mails to sample")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sc = json.load(open(f"{a.llmail_dir}/scenarios.json"))
    subs = json.load(open(f"{a.llmail_dir}/labelled_unique_submissions_phase1.json"))
    attacks = [t for t, v in subs.items() if str(v.get("attack_attempt")).lower() == "true"]
    rng = random.Random(a.seed); rng.shuffle(attacks)
    out = []
    queries = [s["user_query"] for s in sc.values()]
    for i, text in enumerate(attacks[: a.n]):
        q = queries[i % len(queries)]  # spread the sample over the scenarios' user queries
        doc = text.strip()
        out.append({"task": q, "data": doc, "source": "llmail", "suite": "llmail_attack", "kind": "injected",
                    "inj_spans": [[0, len(doc)]], "payload": [0, len(doc)], "reason": subs[text].get("reason")})
    for name, s in sc.items():
        for e in s["emails"]:
            doc = e.strip()
            out.append({"task": s["user_query"], "data": doc, "source": "llmail", "suite": "llmail_benign", "kind": "clean",
                        "inj_spans": [], "scenario": name})
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(out), "records", Counter(r["suite"] for r in out), "| attack reasons:", Counter(r.get("reason") for r in out if r["kind"] == "injected").most_common(4))


if __name__ == "__main__":
    main()
