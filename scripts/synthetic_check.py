#!/usr/bin/env python3
"""Synthetic check of the online guarantee (the paper's appendix): a threshold set in advance breaks when the
stream shifts; audited online control keeps the long-run risk near the target, within the expectation bound.

    python scripts/synthetic_check.py              # 100 runs per stream, as in the paper (about a minute)
    python scripts/synthetic_check.py --runs 10    # a quick look

Each synthetic query has 16 checkpoints with consistency scores c_j. Stopping at checkpoint j changes the answer
with probability 1 - c_j**k: k = 1 on familiar queries, k = 4 or 6 on shifted ones (overconfident scores).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1


def synth_query(rng, shift_k):
    a = rng.normal(-1.0, 1.5)
    j = np.arange(1, 17)
    c = 1 / (1 + np.exp(-(a + 0.35 * j + rng.normal(0, 0.3, 16))))
    return c, shift_k


def synth_outcome(c, k, lam, rng):
    hit = np.where(c >= lam)[0]
    if len(hit) == 0:
        return 0.0, 0.0, 16 * 64        # never stops early -> no loss
    j = hit[0]
    disagree = float(rng.random() > c[j] ** k)
    return 1.0, disagree, (j + 1) * 64


def calibrate(rng0):
    """Offline threshold: the smallest with familiar risk at most alpha (4,000 simulated queries per candidate)."""
    lams, risks = np.linspace(0.5, 0.999, 200), []
    for lam in lams:
        risks.append(np.mean([synth_outcome(*synth_query(rng0, 1), lam, rng0)[1] for _ in range(4000)]))
    i = int(np.argmax(np.array(risks) <= ALPHA))
    return float(lams[i]), float(risks[i])


def run_stream(ks, adapt, lam0, eta=0.1, pi=0.2, seed=0):
    rng = np.random.default_rng(seed)
    th, tmax, L, toks = 0.0, 1.0 - lam0 + 1e-6, [], []
    for k in ks:
        c, _ = synth_query(rng, k)
        early, dis, tk = synth_outcome(c, k, lam0 + th, rng)
        aud = early and rng.random() < pi
        lt = dis / pi if aud else 0.0
        if aud:
            tk = 16 * 64
        L.append(dis)
        toks.append(tk)
        if adapt:
            th = min(max(th + eta * (lt - ALPHA), 0.0), tmax + eta / pi)
    return np.array(L), np.array(toks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=100, help="runs per stream (paper: 100)")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output folder (default: results/)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lam0, risk0 = calibrate(np.random.default_rng(7))
    print(f"offline threshold {lam0:.3f}, familiar risk {risk0:.3f}")
    N = 3000
    streams = {"abrupt shift (ID then overconfident)": np.r_[np.ones(N // 2), np.full(N // 2, 4.0)],
               "adversarial alternation (bursts of 100)": np.tile(np.r_[np.ones(100), np.full(100, 6.0)], N // 200)}
    bound = ALPHA + ((1 - lam0) + 0.1 / 0.2) / (0.1 * N)
    arrs = {"lam0": np.float64(lam0), "alpha": np.float64(ALPHA), "N": np.int64(N), "stream_names": np.array(list(streams))}
    summary = {"lam0": lam0, "bound": bound, "runs": args.runs, "streams": {}}
    for sname, ks in streams.items():
        arrs[f"stream|{sname}"] = ks
        summary["streams"][sname] = {}
        for adapt, ctrl in [(False, "offline"), (True, "online")]:
            res = [run_stream(ks, adapt, lam0, seed=s) for s in range(args.runs)]
            Ls, T_ = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
            arrs[f"{sname}|{ctrl}"] = Ls.astype(np.uint8)
            summary["streams"][sname][ctrl] = float(Ls.mean())
            print(f"{sname:42s} {ctrl:8s} long-run risk={Ls.mean():.3f} (runs: {np.quantile(Ls.mean(1), [0.05, 0.95]).round(3)}) "
                  f"shifted-part risk={Ls[:, ks > 1].mean():.3f} tokens={T_.mean():.0f}")
    print(f"expectation bound at N={N}: {bound:.3f}")
    np.savez_compressed(out / "synthetic_online.npz", **arrs)
    (out / "synthetic_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
