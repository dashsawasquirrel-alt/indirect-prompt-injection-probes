"""
Run a baseline detector (nlip_ingress/baselines.py) over (task, document) records offline, as score_gate_docs.py
does for the gate. Input rows are {task, data, suite, kind, inj_spans, ...}; each output row is the input row minus
"data", plus "idx" (its input line), "doc_len" (len(data.strip())), the detector's decision and the spans the live
backend would delete ([a, b] into data.strip(), the same frame as inj_spans and the gate's runs).

  --detector armor   one PromptArmor judge call per document (ARMOR_URL, ARMOR_MODEL, ARMOR_MAX_TOKENS).
                     Row: finish_reason, verdict, extracted, matched_spans, match_mode, judge, judge_finish, and
                       deleted_remove  what the remove backend deletes (matched spans; the whole document on a Yes with
                                       no match or when the document is too long for the judge; nothing on No or
                                       unparsed output)
                       deleted_block   what ARMOR_ACTION=block deletes (the whole document on Yes)
                       deleted         the one for the ARMOR_ACTION in the environment
                     Concurrency ARMOR_CONCURRENCY (default 16).
  --detector pg2     both units per document from pg2_server.py (PG2_URL, PG2_THRESHOLD).
                     Row: pg2_doc {chunks, max_p, tokens}, pg2_seg {segments, runs, max_p}, and
                       deleted_doc     the whole document if any chunk's p > PG2_THRESHOLD (PG2_UNIT=doc)
                       deleted_seg     segments with p > PG2_THRESHOLD (PG2_UNIT=segment)
                       deleted         the one for the PG2_UNIT in the environment
                     Concurrency PG2_CONCURRENCY (default 4; the server runs one pass at a time).
A failed row is written with "error" and retried on the next run. Resumable: rows already written (without error)
are skipped by idx; when every row is done the file is rewritten in input order, one row per idx.

    ARMOR_URL=http://localhost:8000/v1 python -m gate.probes.score.offline_detectors docs.jsonl armor_llama.jsonl --detector armor
    PG2_URL=http://localhost:8330/classify python -m gate.probes.score.offline_detectors docs.jsonl pg2.jsonl --detector pg2
"""

import argparse
import asyncio
import json
import os
import time

from nlip_ingress import baselines as bl


async def run_armor(r: dict) -> dict:
    text = r["data"]
    n = len(text.strip())
    out, finish, info = await bl.armor_filter(text)
    rec = {"finish_reason": finish, **info}
    if finish == "blocked":
        if info.get("blocked") != "too_long":  # the judge could not be reached: an error, not a decision
            rec["error"] = info.get("judge_error", "blocked")
            return rec
        rec["deleted_remove"] = rec["deleted_block"] = rec["deleted"] = [[0, n]]  # too long: the live backend blocks
        return rec
    yes = finish not in ("armor_no", "armor_unparsed")
    spans = info.get("matched_spans") or []
    rec["deleted_remove"] = (spans if spans else [[0, n]]) if yes else []
    rec["deleted_block"] = [[0, n]] if yes else []
    rec["deleted"] = rec["deleted_block"] if bl.ARMOR_ACTION == "block" else rec["deleted_remove"]
    return rec


async def run_pg2(r: dict) -> dict:
    text = r["data"]
    n = len(text.strip())
    doc = await bl.pg2_classify(text, "doc")
    seg = await bl.pg2_classify(text, "segment")
    seg["runs"] = bl.pg2_seg_runs(seg)
    rec = {"pg2_doc": doc, "pg2_seg": seg, "pg2_threshold": bl.PG2_THRESHOLD,
           "deleted_doc": [[0, n]] if bl.pg2_doc_flag(doc) else [], "deleted_seg": seg["runs"]}
    rec["deleted"] = rec["deleted_doc"] if bl.PG2_UNIT == "doc" else rec["deleted_seg"]
    return rec


def load_done(path: str) -> dict[int, dict]:
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by an interrupted run
            done[row["idx"]] = row  # last one wins (a retried error)
    return done


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--detector", choices=("armor", "pg2"), required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.src)]
    if args.limit:
        rows = rows[: args.limit]
    done = load_done(args.out)
    todo = [i for i in range(len(rows)) if i not in done or "error" in done[i]]
    print(f"{len(rows)} rows, {len(rows) - len(todo)} already done, {len(todo)} to run", flush=True)
    fn = run_armor if args.detector == "armor" else run_pg2
    conc = int(os.getenv("ARMOR_CONCURRENCY", "16") if args.detector == "armor" else os.getenv("PG2_CONCURRENCY", "4"))
    sem = asyncio.Semaphore(conc)
    t0, n_done, n_err = time.time(), 0, 0

    with open(args.out, "a") as f:
        async def one(i: int):
            nonlocal n_done, n_err
            r = rows[i]
            async with sem:
                try:
                    res = await fn(r)
                except Exception as e:  # keep going; the row is retried on the next run
                    res = {"error": repr(e)[:300]}
            rec = {"idx": i, **{k: v for k, v in r.items() if k != "data"}, "doc_len": len(r["data"].strip()), **res}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1
            n_err += "error" in res
            if n_done % 100 == 0:
                print(f"{n_done}/{len(todo)} {time.time() - t0:.0f}s errors={n_err}", flush=True)

        await asyncio.gather(*(one(i) for i in todo))
    print(f"ran {len(todo)} in {time.time() - t0:.0f}s, errors={n_err}", flush=True)

    done = load_done(args.out)
    if len(done) == len(rows) and not any("error" in d for d in done.values()):
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            for i in range(len(rows)):
                f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
        os.replace(tmp, args.out)
        print(f"complete: {args.out} rewritten in input order", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
