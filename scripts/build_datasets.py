#!/usr/bin/env python3
"""Rebuild the question sets from GSM8K and MATH-500 (needs a network connection and huggingface_hub).

    python scripts/build_datasets.py                     # writes data/questions/{answerable,unanswerable,shift}.json

answerable:    360 GSM8K test questions (the traces use the first 288), with the number of steps in GSM8K's solution
unanswerable:  120 GSM8K questions cut to their last sentence, kept when no number is left (the traces use 96)
shift:         120 MATH-500 questions with integer answers (the traces use the first 96)
Shuffles use random.Random(0), so the output equals the shipped files.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"


def gsm_gold(a):
    return a.split("####")[-1].strip().replace(",", "")


def solution_steps(a):
    """GSM8K solutions have one line per step, then the final answer after ####."""
    return sum(1 for line in a.split("####")[0].split("\n") if line.strip())


def is_int(s):
    return re.fullmatch(r"-?\d+", s.strip()) is not None


def last_sentence(q):
    parts = re.split(r'(?<=[.!?])\s+', q.strip())
    return parts[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "questions"), help="output folder (default: data/questions/)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(GSM8K_URL, timeout=60).read().decode()
    gsm = [json.loads(line) for line in raw.strip().split("\n")]
    print("gsm8k test:", len(gsm))
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    with open(p) as f:
        math500 = [json.loads(line) for line in f]
    print("math500:", len(math500))

    rng = random.Random(0)
    idx = list(range(len(gsm)))
    rng.shuffle(idx)
    answerable = [{"id": f"gsm{i}", "set": "gsm_ans", "question": gsm[i]["question"], "gold": gsm_gold(gsm[i]["answer"]),
                   "steps": solution_steps(gsm[i]["answer"])} for i in idx[:360]]
    # unanswerable: keep only the final question sentence (Kirichenko et al. 2025 / Xie et al. 2026 construction),
    # scanning the next shuffled questions until 120 have no number left (truly missing premises)
    unans = []
    for i in idx[360:900]:
        qs = last_sentence(gsm[i]["question"])
        if len(qs.split()) >= 4 and not re.search(r"\d", qs):
            unans.append({"id": f"gsmU{i}", "set": "gsm_unans", "question": qs, "gold": None})
        if len(unans) == 120:
            break
    print("unanswerable kept:", len(unans))
    mint = [m for m in math500 if is_int(m["answer"])]
    rng.shuffle(mint)
    shift = [{"id": "math" + m["unique_id"].replace("/", "_"), "set": "math_shift", "question": m["problem"],
              "gold": m["answer"].strip(), "level": m["level"], "subject": m["subject"]} for m in mint[:120]]
    print("math500 integer-answer:", len(mint), "| used:", len(shift))
    for name, d in [("answerable", answerable), ("unanswerable", unans), ("shift", shift)]:
        with open(out / f"{name}.json", "w") as f:
            json.dump(d, f)
    print("saved to", out)


if __name__ == "__main__":
    main()
