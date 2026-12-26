#!/usr/bin/env python3
"""Reproduce the paper's tables from the shipped traces.

    python scripts/reproduce_paper.py                      # everything but the added analyses (about 5 minutes)
    python scripts/reproduce_paper.py --splits 5 --online-splits 2 --no-sensitivity    # a quick look

Writes CSV files and summary.md to results/ (or --out). A full run is then compared with reference/, the
paper's own outputs. Probe scores are float32, so their 7th digit depends on the CPU kernel and thread count of
the maths library, which can move a few decisions. With OpenBLAS's AVX-512 kernel on two threads every file comes
out bit for bit as the paper's: on a CPU with AVX-512, set OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=2.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from triage.core import METHODS, TRI, build, full_split_v2  # noqa: E402
from triage.data import load_records  # noqa: E402

TG = "TRIAGE + gate (+extended budget)"


def q025(x):
    return np.quantile(x, 0.025)


def q975(x):
    return np.quantile(x, 0.975)


def descriptives(recs):
    """Full-reasoning accuracy, natural endings and tokens; accuracy against the budget (paper script 03)."""
    ID = [r for r in recs if r["set"] in ("gsm_ans", "gsm_unans")]
    OOD = [r for r in recs if r["set"] == "math_shift"]
    Q_id, Q_ood, Q_ext = build(ID, 1024), build(OOD, 1024), build(OOD, 1536)
    desc = []
    for name, QQ in [("GSM8K answerable (budget 1024)", [q for q in Q_id if q["set"] == "gsm_ans"]),
                     ("GSM8K unanswerable (budget 1024)", [q for q in Q_id if q["set"] == "gsm_unans"]),
                     ("MATH-500 integer answers (budget 1024)", Q_ood), ("MATH-500 integer answers (budget 1536)", Q_ext)]:
        desc.append(dict(set=name, n=len(QQ), accuracy=np.mean([q["final_correct"] for q in QQ]),
                         ended_naturally=np.mean([q["t"][-1] < q["T"] for q in QQ]),
                         mean_reasoning_tokens=np.mean([q["t"][-1] for q in QQ]),
                         checkpoints_per_query=np.mean([q["n_reg"] for q in QQ])))
    curve = []
    for name, RR, Tmax in [("GSM8K answerable", [r for r in recs if r["set"] == "gsm_ans"], 1024), ("MATH-500 (shift)", OOD, 1536)]:
        for T_ in range(128, Tmax + 1, 64):
            QQ = build(RR, T_)
            curve.append(dict(set=name, budget=T_, n=len(QQ), accuracy=np.mean([q["final_correct"] for q in QQ]),
                              mean_tokens=np.mean([q["t"][-1] for q in QQ])))
    return pd.DataFrame(desc), pd.DataFrame(curve), Q_id, Q_ood, {q["id"]: q for q in Q_ext}


def summarize_splits(d):
    """Means over the splits per test set and controller, with 2.5th and 97.5th percentiles; viol: share over the 0.1 target."""
    g = d.assign(viol=(d.disagree > 0.1) | (d.prem > 0.1)).groupby(["eval", "method"], sort=False)
    s = g[["tokens", "correct", "wrong", "abst", "disagree", "prem", "probes", "viol", "flag_rate"]].mean()
    for c in ["tokens", "correct", "wrong", "abst"]:
        s[c + "_lo"] = g[c].agg(q025)
        s[c + "_hi"] = g[c].agg(q975)
    s["utility"] = s.correct - s.wrong
    s["acc_answering"] = s.correct / (s.correct + s.wrong)
    return s


def online_tables(ONL, two_phases=True):
    """Risk, accuracy and tokens of each online controller, per phase of the stream (paper script 04)."""
    orows = []
    for sd, onl in ONL.items():
        for wrap, res in onl.items():
            for ctrl, v in res.items():
                n = len(v["tokens"]) // 2
                phases = [("familiar phase", slice(0, n)), ("MATH phase", slice(n, 2 * n)), ("whole stream", slice(0, 2 * n))]
                for ph, sl in phases if two_phases else phases[-1:]:
                    orows.append(dict(split=sd, base=wrap, controller=ctrl, phase=ph, R1=v["disagree"][sl].mean(),
                                      R2=v["prem"][sl].mean(), correct=v["correct"][sl].mean(), wrong=v["wrong"][sl].mean(),
                                      abst=v["abst"][sl].mean(), tokens=(v["tokens"][sl] + v["audit_tokens"][sl]).mean(),
                                      audit_tokens=v["audit_tokens"][sl].mean(), flagged=v["flag"][sl].mean(),
                                      final_theta_s=v["th_s"][sl][-1], final_theta_a=v["th_a"][sl][-1]))
    odf = pd.DataFrame(orows)
    keys = ["base", "phase", "controller"]
    osum = odf.groupby(keys, sort=False)[["R1", "R2", "correct", "wrong", "abst", "tokens", "audit_tokens", "flagged"]].mean()
    for r in ["R1", "R2"]:
        osum["viol_" + r] = odf.assign(v=odf[r] > 0.1).groupby(keys, sort=False)["v"].mean()
        osum["max_" + r] = odf.groupby(keys, sort=False)[r].max()
    return odf, osum.reset_index()


def online_losses(ONL):
    """The per-question losses of every stream, for the online figure (0/1 values as uint8)."""
    splits = sorted(ONL)
    arrs = {"splits": np.array(splits)}
    for base in ["TRIAGE", "stability"]:
        for ctrl in ["offline", "online audits", "gate", "gate + online audits"]:
            for metric in ["disagree", "prem"]:
                arrs[f"{base}|{ctrl}|{metric}"] = np.stack([ONL[sd][base][ctrl][metric] for sd in splits]).astype(np.uint8)
    return arrs


def paired_differences(df2):
    """Per-split differences between two controllers (paper script 05)."""
    def paired(ev, a, b, cols=("tokens", "correct", "wrong")):
        A_ = df2[(df2["eval"] == ev) & (df2.method == a)].set_index("split")
        B_ = df2[(df2["eval"] == ev) & (df2.method == b)].set_index("split")
        out = {}
        for c in cols:
            d = (A_[c] - B_[c]).dropna()
            out[c] = (d.mean(), np.quantile(d, 0.025), np.quantile(d, 0.975), int((d < 0).sum()), int((d > 0).sum()), len(d))
        return out
    pairs = {}
    for ev, a, b in [("ID test", TRI, "full budget"), ("ID test", TRI, "confidence (DEER-like)"),
                     ("ID test", TRI, "consistency probe (ThoughtCal-like)"), ("ID test", TRI, "Conformal-Thinking-like (dual threshold)"),
                     ("ID test", TRI, "TRIAGE-g (correctness stop + success abstain)"),
                     ("shift (MATH)", TG, "full budget"), ("shift (MATH)", TG, TRI)]:
        pairs[(ev, a, b)] = paired(ev, a, b)
    return pd.DataFrame([dict(eval=k[0], method=k[1], minus=k[2], metric=c, mean=v[0], lo=v[1], hi=v[2], n_lower=v[3],
                              n_higher=v[4], n=v[5]) for k, d in pairs.items() for c, v in d.items()])


def probe_cost(recs):
    """Tokens per forced-answer probe: the fixed suffix (prefill) and the decoded answer, with the Qwen3 tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    suf_mid = tok.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
                         "directly now.\n</think>\n\nThe final answer is $\\boxed{", add_special_tokens=False)
    suf_nat = tok.encode("\n</think>\n\nThe final answer is $\\boxed{", add_special_tokens=False)
    dec = [len(tok.encode(c["raw"], add_special_tokens=False)) + (1 if c["closed"] else 0)
           for r in recs for c in r["ckpts"] if not c["natural"]]
    return dict(prefill=len(suf_mid), decode=float(np.mean(dec)), prefill_nat=len(suf_nat))


SHORT = {"full budget": "Full reasoning", "full budget (extended, 1536)": "Full reasoning, 1536 tokens",
         "static budget": "Static budget", "confidence (DEER-like)": "Answer confidence (DEER-like)",
         "answer stability (Dynasor-like)": "Answer stability (Dynasor-like)",
         "correctness probe (LYNX-like)": "Correctness probe (LYNX-like)",
         "consistency probe (ThoughtCal-like)": "Consistency probe (ThoughtCal-like)", "regret probe": "Regret probe",
         "gain forecaster (Re-FORC-like)": "Gain forecaster (Re-FORC-like)",
         "Conformal-Thinking-like (dual threshold)": "Dual threshold (Conformal-Thinking-like)",
         "ablation: consistency stop + correctness abstain": "Ablation: correctness abstain",
         "TRIAGE-g (correctness stop + success abstain)": "TRIAGE-g: correctness stop",
         TRI: "TRIAGE without gate", TG: "**TRIAGE**",
         "TRIAGE + gate (Mahalanobis only) (+extended budget)": "TRIAGE, Mahalanobis-only gate"}


def summary_markdown(off2, n_splits):
    lines = [f"# Results over {n_splits} random splits", "",
             "R1: answered early with a different answer than full reasoning. R2: abstained although full reasoning "
             "was right. Over target: share of splits where R1 or R2 exceeds 0.1.", ""]
    for ev, title in [("ID test", "Familiar questions (GSM8K, 25% unanswerable)"), ("shift (MATH)", "Shift (MATH-500)")]:
        lines += [f"## {title}", "", "| Controller | Tokens | Correct | Wrong | Abstain | R1 | R2 | Over target |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m, r in off2.loc[ev].iterrows():
            lines.append(f"| {SHORT.get(m, m)} | {r.tokens:.0f} | {r.correct:.3f} | {r.wrong:.3f} | {r.abst:.3f} | "
                         f"{r.disagree:.3f} | {r.prem:.3f} | {100 * r.viol:.0f}% |")
        lines.append("")
    return "\n".join(lines)


def _paper_rounding(table: pd.DataFrame, col: str) -> np.ndarray:
    """A column as the paper prints it: tokens as whole numbers, probe counts with one decimal, the rest with three."""
    x = table[col].to_numpy(float)
    if "tokens" in col or col == "probes":
        return np.round(x, 0 if "tokens" in col else 1)
    return np.where(table["metric"] == "tokens", np.round(x), np.round(x, 3)) if "metric" in table else np.round(x, 3)


def compare_splits(out: Path, ref: Path, name: str) -> None:
    """Print how many of a file's per-split rows are the paper's."""
    a, b = pd.read_csv(out / f"{name}.csv"), pd.read_csv(ref / f"{name}.csv")
    cols = ["tokens", "correct", "wrong", "abst", "disagree", "prem"]
    same = ((a[cols] - b[cols]).abs().max(axis=1) <= 1e-9) & (a.method == b.method) & (a.split == b.split)
    print(f"  {name}.csv: per-split results identical in {int(same.sum())} of {len(b)} rows"
          + ("" if same.all() else "; the others: " + ", ".join(sorted(set(b.method[~same])))))


def compare_tables(out: Path, ref: Path, names: list[str]) -> bool:
    """Check that every number the paper reports comes out the same at the paper's rounding."""
    ok = True
    for name in names:
        if not (out / f"{name}.csv").is_file():
            continue
        a, b = pd.read_csv(out / f"{name}.csv"), pd.read_csv(ref / f"{name}.csv")
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            print(f"  {name}.csv: different shape or columns"); ok = False; continue
        worst, n_round = 0.0, 0
        for c in b.columns:
            if not pd.api.types.is_numeric_dtype(b[c]):
                if not a[c].astype(str).equals(b[c].astype(str)):
                    print(f"  {name}.csv: column {c} differs"); ok = False
                continue
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.where(both_nan | (x == y), 0.0, np.abs(x - y))
            worst = max(worst, float(np.nanmax(d)) if len(d) else 0.0)
            n_round += int((~both_nan & (_paper_rounding(a, c) != _paper_rounding(b, c))).sum())
        ok &= n_round == 0
        print(f"  {name + '.csv':30s} largest difference {worst:.1e}; values that differ after rounding: {n_round}")
    print("Every number the paper reports is reproduced at the paper's rounding." if ok else
          "Some rounded numbers differ from the paper; see above.")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=60, help="random splits (paper: 60)")
    ap.add_argument("--online-splits", type=int, default=30, help="splits that also run online streams (paper: 30)")
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the risk-target and audit-rate analyses")
    ap.add_argument("--probe-cost", action="store_true", help="count probe tokens with the Qwen3 tokenizer (needs transformers)")
    ap.add_argument("--data", default=None, help="data folder (default: the repository's data/)")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output folder (default: results/)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    recs = load_records(args.data)
    desc, curve, Q_id, Q_ood, ood_ext = descriptives(recs)
    desc.to_csv(out / "descriptives.csv", index=False)
    curve.to_csv(out / "accuracy_vs_budget.csv", index=False)
    print(desc.round(3).to_string(index=False), flush=True)

    ROWS, AUR, ONL, INFO, BYT, CERT = [], [], {}, [], [], []
    for sd in range(args.splits):
        rows, aur, onl, info, byt, cert = full_split_v2(sd, Q_id, Q_ood, ood_ext, do_online=(sd < args.online_splits))
        ROWS += rows; AUR += aur; INFO.append(info); BYT += byt
        CERT += [dict(split=sd, method=m, lam_s=ls, lam_a=la) for m, (ls, la) in cert.items()]
        if onl:
            ONL[sd] = onl
        if (sd + 1) % 10 == 0 or sd + 1 == args.splits:
            print(f"split {sd + 1}/{args.splits} done, {time.time() - t0:.0f} s", flush=True)
    df2 = pd.DataFrame(ROWS)
    df2.to_csv(out / "offline_splits.csv", index=False)
    pd.DataFrame(AUR).to_csv(out / "signal_roles_auroc.csv", index=False)
    gf = pd.DataFrame(INFO)
    gf.to_csv(out / "gate_flags.csv", index=False)
    pd.DataFrame(BYT).to_csv(out / "by_question_type.csv", index=False)
    pd.DataFrame(CERT).to_csv(out / "certified_thresholds.csv", index=False)

    off2 = summarize_splits(df2)
    off2.reset_index().to_csv(out / "offline_summary.csv", index=False)
    A2 = pd.DataFrame(AUR).groupby(["eval", "role", "signal"])["auroc"].agg(["mean", q025, q975])
    A2.reset_index().to_csv(out / "signal_roles_summary.csv", index=False)
    paired_differences(df2).to_csv(out / "paired_differences.csv", index=False)
    if ONL:
        odf, osum = online_tables(ONL)
        odf.to_csv(out / "online_summary_by_split.csv", index=False)
        osum.to_csv(out / "online_summary.csv", index=False)
        np.savez_compressed(out / "online_losses.npz", **online_losses(ONL))
        n_stream = len(next(iter(ONL.values()))["TRIAGE"]["offline"]["tokens"])
        print(f"online bound in expectation, N = {n_stream}: {0.1 + (1 + 0.1 / 0.2) / (0.1 * n_stream):.4f}")

    if not args.no_sensitivity:
        key = {k: METHODS[k] for k in ["confidence (DEER-like)", "consistency probe (ThoughtCal-like)",
                                       "Conformal-Thinking-like (dual threshold)", TRI]}
        SENS = []
        for a in [0.05, 0.2]:
            for sd in range(min(30, args.splits)):
                rows = full_split_v2(sd, Q_id, Q_ood, ood_ext, a1=a, a2=a, do_online=False, methods=key)[0]
                for r in rows:
                    r["alpha"] = a
                SENS += rows
        sdf = pd.DataFrame(SENS)
        sdf["viol"] = (sdf.disagree > sdf.alpha) | (sdf.prem > sdf.alpha)
        sdf.groupby(["alpha", "eval", "method"])[["tokens", "correct", "wrong", "abst", "disagree", "prem", "viol"]] \
            .mean().reset_index().to_csv(out / "sensitivity_alpha.csv", index=False)
        PI = []
        mk = {k: METHODS[k] for k in [TRI, "answer stability (Dynasor-like)"]}
        for pi in [0.1, 0.3]:
            for sd in range(min(15, args.splits)):
                onl = full_split_v2(sd, Q_id, Q_ood, ood_ext, do_online=True, pi=pi, methods=mk)[2]
                for wrap, res in onl.items():
                    for ctrl in ["online audits", "gate + online audits"]:
                        v = res[ctrl]; n = len(v["tokens"]) // 2
                        PI.append(dict(pi=pi, split=sd, base=wrap, controller=ctrl, R1_math=v["disagree"][n:].mean(),
                                       R2_math=v["prem"][n:].mean(), R1_all=v["disagree"].mean(), R2_all=v["prem"].mean(),
                                       tokens=(v["tokens"] + v["audit_tokens"]).mean()))
        pd.DataFrame(PI).groupby(["pi", "base", "controller"])[["R1_math", "R2_math", "R1_all", "R2_all", "tokens"]] \
            .mean().reset_index().to_csv(out / "sensitivity_audit_rate.csv", index=False)
        print(f"sensitivity analyses done, {time.time() - t0:.0f} s", flush=True)

    if args.probe_cost:
        cost = probe_cost(recs)
        (out / "probe_cost.json").write_text(json.dumps(cost))
        print("probe cost:", cost)

    (out / "summary.md").write_text(summary_markdown(off2, args.splits) + "\n")
    print("\n" + summary_markdown(off2, args.splits))
    tri = df2[(df2.method == TRI) & (df2["eval"] == "ID test")]
    print(f"TRIAGE certified abstention in {(tri.lam_a > -1).sum()} of {len(tri)} splits.")
    print(f"Wrote {out} in {time.time() - t0:.0f} s.")
    if args.splits == 60 and args.online_splits == 30 and not args.no_sensitivity:
        print("\nComparison with reference/ (the paper's outputs):")
        compare_splits(out, ROOT / "reference", "offline_splits")
        compare_tables(out, ROOT / "reference", ["descriptives", "accuracy_vs_budget", "offline_summary", "signal_roles_summary",
                                                 "online_summary", "sensitivity_alpha", "sensitivity_audit_rate", "paired_differences"])


if __name__ == "__main__":
    main()
