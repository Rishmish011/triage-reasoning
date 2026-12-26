#!/usr/bin/env python3
"""Draw the paper's figures from saved results.

    python scripts/make_figures.py                          # from results/ (run the scripts under NEEDS first)
    python scripts/make_figures.py --results reference      # straight from the paper's own outputs

Writes familiar.png, shift_risk.png, online.png, signals.png, budget.png and synthetic.png to figures/ (or --out).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEEDS = {"offline_splits.csv": "reproduce_paper.py", "offline_summary.csv": "reproduce_paper.py",
         "signal_roles_summary.csv": "reproduce_paper.py", "accuracy_vs_budget.csv": "reproduce_paper.py",
         "online_losses.npz": "reproduce_paper.py", "near_shift_splits.csv": "added_analyses.py",
         "synthetic_online.npz": "synthetic_check.py"}
W = 5.38   # NeurIPS text width 5.5 in, less what an outside legend adds back
TRI = "TRIAGE (consistency stop + success abstain)"
TG = "TRIAGE + gate (+extended budget)"
FIG_METHODS = ["full budget", "static budget", "confidence (DEER-like)", "answer stability (Dynasor-like)",
               "correctness probe (LYNX-like)", "consistency probe (ThoughtCal-like)", "gain forecaster (Re-FORC-like)",
               "Conformal-Thinking-like (dual threshold)", TRI, TG]
SHORT = {"full budget": "Full reasoning", "static budget": "Static budget", "confidence (DEER-like)": "Confidence (DEER-like)",
         "answer stability (Dynasor-like)": "Stability (Dynasor-like)", "correctness probe (LYNX-like)": "Correctness (LYNX-like)",
         "consistency probe (ThoughtCal-like)": "Consistency (TC-like)", "gain forecaster (Re-FORC-like)": "Gain (Re-FORC-like)",
         "Conformal-Thinking-like (dual threshold)": "Dual threshold (CT-like)", TRI: "TRIAGE without gate", TG: "TRIAGE"}
MARK = dict(zip(FIG_METHODS, ["s", "D", "^", "v", "<", ">", "P", "X", "o", "o"]))
COL = dict(zip(FIG_METHODS[:8], ["#6B6B6B", "#8C6D46", "#4C7A9C", "#7A6A9C", "#5E8C6A", "#3F6E8C", "#9C6A6A", "#6A8C8C"]))
COL[TRI], COL[TG] = "#D9822B", "#B8480E"
GREY = "#6B6B6B"


def style():
    """The same look on every machine: start from matplotlib's built-in defaults, not any local matplotlibrc,
    and use DejaVu Sans, which ships with matplotlib."""
    plt.rcdefaults()
    plt.rcParams.update({"figure.dpi": 100, "text.hinting": "default",   # stock values, in case the defaults were changed
                         "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                         "axes.titlelocation": "left", "axes.titleweight": "normal", "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def goodness_arrow(ax, text, loc="upper left"):
    up = not text.startswith("lower")
    x, ha = (0.02, "left") if loc.endswith("left") else (0.98, "right")
    y, va = (0.98, "top") if loc.startswith("upper") else (0.02, "bottom")
    ax.text(x, y, ("\u2191 " if up else "\u2193 ") + text, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=GREY)


def q025(x):
    return np.quantile(x, 0.025)


def q975(x):
    return np.quantile(x, 0.975)


def rolling(x, w=100):
    c = np.cumsum(np.r_[0, x])
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def fig_familiar(df2, out):
    """Correct and wrong answers against reasoning tokens on familiar questions; points are means over splits,
    bars the 2.5th to 97.5th percentiles across the 60 splits."""
    d = df2[(df2["eval"] == "ID test") & df2.method.isin(FIG_METHODS)]
    agg = d.groupby("method").agg(t=("tokens", "mean"), tl=("tokens", q025), th=("tokens", q975),
                                  correct=("correct", "mean"), correctl=("correct", q025), correcth=("correct", q975),
                                  wrong=("wrong", "mean"), wrongl=("wrong", q025), wrongh=("wrong", q975))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")
    for ax, (y, lab) in zip(axes, [("correct", "Correct answers (share)"), ("wrong", "Wrong answers (share)")]):
        for m in FIG_METHODS:
            r = agg.loc[m]
            foc = m in (TRI, TG)
            ax.errorbar(r.t, r[y], xerr=[[r.t - r.tl], [r.th - r.t]], yerr=[[r[y] - r[y + "l"]], [r[y + "h"] - r[y]]],
                        fmt=MARK[m], ms=6 if foc else 4.5, color=COL[m], mfc="white" if m == TRI else COL[m], mec=COL[m],
                        mew=1.2, elinewidth=0.6, capsize=0, zorder=3 if foc else 2)
        ax.set_xlabel("Reasoning tokens per question")
        ax.set_ylabel(lab)
        ax.margins(0.06)
        ax.grid(True, color="#E6E6E6", lw=0.5, zorder=0)
    panel_letter(axes[0], "a", dx=-0.2)
    panel_letter(axes[1], "b", dx=-0.2)
    goodness_arrow(axes[0], "higher = better")
    goodness_arrow(axes[1], "lower = better", loc="lower right")
    h = [Line2D([], [], marker=MARK[m], ls="", color=COL[m], mfc="white" if m == TRI else COL[m], mec=COL[m], mew=1.2,
                ms=6 if m in (TRI, TG) else 4.5, label=SHORT[m].split(" (")[0]) for m in FIG_METHODS]
    fig.legend(handles=h, loc="outside lower center", ncols=5, frameon=False, handlelength=0.8, handletextpad=0.45,
               columnspacing=1.1)
    fig.savefig(out / "familiar.png")
    plt.close(fig)


def fig_shift_risk(df2, near, out):
    """Realized risk (the larger of R1 and R2) of each split's certified thresholds on familiar test sets, on harder GSM8K
    questions and on MATH-500; black tick: median; right-hand numbers: share of splits over the 0.1 target."""
    order = FIG_METHODS[1:]
    panels = [("Familiar", df2[df2["eval"] == "ID test"]), ("Harder GSM8K", near), ("MATH-500", df2[df2["eval"] == "shift (MATH)"])]
    risk = {(t, m): np.maximum(d[d.method == m].disagree, d[d.method == m].prem).to_numpy() for t, d in panels for m in order}
    xmax = max(v.max() for v in risk.values())
    fig, axes = plt.subplots(1, 3, figsize=(5.35, 2.5), layout="constrained", sharey=True)
    rng_j = np.random.default_rng(0)
    for ax, (title, _), letter in zip(axes, panels, "abc"):
        for i, m in enumerate(order):
            v, y0 = risk[(title, m)], len(order) - 1 - i
            y = y0 + np.linspace(-0.26, 0.26, len(v))[rng_j.permutation(len(v))]
            ax.scatter(v, y, s=4, color=COL[m], alpha=0.45, lw=0, zorder=2)
            ax.plot([np.median(v)] * 2, [y0 - 0.34, y0 + 0.34], color="black", lw=1.3, zorder=3)
            ax.text(xmax + 0.115, y0, f"{100 * (v > 0.1).mean():.0f}%", va="center", ha="right", fontsize=7, color="#3A3A3A")
        ax.text(xmax + 0.115, len(order) - 0.48, "over", va="bottom", ha="right", fontsize=7, color="#3A3A3A")
        ax.axvline(0.1, color=GREY, lw=0.8, ls="--", zorder=1)
        ax.set_xlim(-0.012, xmax + 0.12)
        ax.set_ylim(-0.6, len(order) + 0.15)
        ax.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
        ax.grid(True, axis="x", color="#E6E6E6", lw=0.5, zorder=0)
        ax.set_title(title)
        panel_letter(ax, letter, dx=-0.09)
    axes[0].set_yticks(range(len(order) - 1, -1, -1), [SHORT[m] for m in order])
    fig.supxlabel("Realized risk, the larger of the two", fontsize=9)
    fig.savefig(out / "shift_risk.png")
    plt.close(fig)


def fig_online(losses, out):
    """Risk in the last 100 questions of streams of 600 familiar then 600 MATH questions; lines: mean over the
    streams, bands: 10th to 90th percentiles."""
    ctrls = ["offline", "online audits", "gate", "gate + online audits"]
    clab = {"offline": "certified thresholds, fixed", "online audits": "+ audits", "gate": "+ gate", "gate + online audits": "+ gate + audits"}
    ccol = {"offline": GREY, "online audits": "#4C7A9C", "gate": "#C9A227", "gate + online audits": "#B8480E"}
    cls = {"offline": "-", "online audits": "--", "gate": ":", "gate + online audits": "-"}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), layout="constrained")
    for ax, (base, key, lab, ttl) in zip(axes, [("TRIAGE", "prem", "Premature abstention", "TRIAGE"),
                                               ("stability", "disagree", "Changed answers", "Answer-stability rule")]):
        top = 0
        for ctrl in ctrls:
            L = losses[f"{base}|{ctrl}|{key}"].astype(float)
            M = np.stack([rolling(row) for row in L])[:, 99:]
            x = np.arange(100, 100 + M.shape[1])
            mu, lo, hi = M.mean(0), np.quantile(M, 0.1, 0), np.quantile(M, 0.9, 0)
            top = max(top, hi.max())
            ax.fill_between(x, lo, hi, color=ccol[ctrl], alpha=0.10, lw=0)
            ax.plot(x, mu, color=ccol[ctrl], ls=cls[ctrl], lw=1.6 if ctrl == "gate + online audits" else 1.2, label=clab[ctrl])
        ax.set_ylim(0, top * 1.1)
        ax.set_xlim(0, 1210)
        ax.axvline(600, color="#3A3A3A", lw=0.7)
        ax.axhline(0.1, color=GREY, lw=0.7, ls="--")
        ax.text(615, top * 1.07, "switch to MATH", fontsize=7, color="#3A3A3A", va="top")
        ax.set_xlabel("Position in the stream (questions)")
        ax.set_ylabel(lab)
        ax.grid(True, color="#E6E6E6", lw=0.5)
        ax.set_title(ttl)
    panel_letter(axes[0], "a", dx=-0.2)
    panel_letter(axes[1], "b", dx=-0.2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(out / "online.png")
    plt.close(fig)


def fig_signals(A2, out):
    """AUROC of each signal for the two decisions, each score turned the way its meaning suits the decision; filled:
    familiar test sets, hollow: MATH; bars: 2.5th to 97.5th percentiles over the 60 splits."""
    sig = ["consistency probe", "answer confidence", "correctness probe", "regret probe (1-r)", "answer stability",
           "gain forecaster (neg. gain rate)", "success forecast"]
    sigl = {"consistency probe": "Consistency probe", "answer confidence": "Answer confidence", "correctness probe": "Correctness probe",
            "regret probe (1-r)": "Regret probe", "answer stability": "Answer stability",
            "gain forecaster (neg. gain rate)": "Gain forecaster", "success forecast": "Success forecast"}
    yp = {s: len(sig) - 1 - i for i, s in enumerate(sig)}
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.8), layout="constrained", sharey=True)
    for ax, role, xl in zip(axes, ["stop", "abandon"], ["AUROC: will the answer stay?", "AUROC: will full reasoning be right?"]):
        for s in sig:
            foc = (role == "stop" and s == "consistency probe") or (role == "abandon" and s == "success forecast")
            col = "#B8480E" if foc else "#4C6A8C"
            r, r2 = A2.loc[("ID test", role, s)], A2.loc[("shift (MATH)", role, s)]
            ax.errorbar(r["mean"], yp[s] + 0.13, xerr=[[r["mean"] - r["q025"]], [r["q975"] - r["mean"]]], fmt="o", ms=4.5,
                        color=col, elinewidth=0.8, capsize=0)
            ax.errorbar(r2["mean"], yp[s] - 0.13, xerr=[[r2["mean"] - r2["q025"]], [r2["q975"] - r2["mean"]]], fmt="o", ms=4.5,
                        mfc="white", mec=col, mew=1.1, color=col, elinewidth=0.8, capsize=0)
        ax.axvline(0.5, color=GREY, lw=0.7, ls="--")
        ax.set_xlim(0.35, 1.0)
        ax.set_ylim(-0.6, len(sig) - 0.3)
        ax.grid(True, axis="x", color="#E6E6E6", lw=0.5)
        ax.set_xlabel(xl)
    axes[0].set_yticks(list(yp.values()))
    axes[0].set_yticklabels([sigl[s] for s in yp])
    panel_letter(axes[0], "a", dx=-0.05)
    panel_letter(axes[1], "b", dx=-0.05)
    prox = [Line2D([], [], marker="o", ls="", color="#3A3A3A", ms=4.5, label="familiar test"),
            Line2D([], [], marker="o", ls="", mfc="white", mec="#3A3A3A", mew=1.1, ms=4.5, label="MATH shift"),
            Line2D([], [], marker="o", ls="", color="#B8480E", ms=4.5, label="TRIAGE's head for that decision")]
    fig.legend(handles=prox, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(out / "signals.png")
    plt.close(fig)


def fig_budget(cdf, off2, out):
    """Accuracy of full reasoning cut at budgets from 128 tokens up, against tokens spent; TRIAGE points on MATH."""
    rg, rn, rf = off2.loc[("shift (MATH)", TG)], off2.loc[("shift (MATH)", TRI)], off2.loc[("shift (MATH)", "full budget")]
    fig, ax = plt.subplots(figsize=(4.08, 2.9), layout="constrained")
    for name, col in [("GSM8K answerable", "#4C6A8C"), ("MATH-500 (shift)", "#3A3A3A")]:
        c = cdf[cdf.set == name]
        ax.plot(c.mean_tokens, c.accuracy, color=col, marker=".", ms=4, lw=1.2)
    ax.text(870, 0.70, "GSM8K, full\nreasoning", color="#4C6A8C", va="center", fontsize=8)
    ax.text(1400, 0.60, "MATH, full reasoning", color="#3A3A3A", va="bottom", ha="right", fontsize=8)
    ax.plot(rg.tokens, rg.correct, "o", ms=6, color="#B8480E")
    ax.text(rg.tokens + 10, rg.correct - 0.03, "TRIAGE", color="#B8480E", fontsize=8, va="top", ha="center")
    ax.plot(rn.tokens, rn.correct, "o", ms=6, mfc="white", mec="#D9822B", mew=1.2)
    ax.text(rn.tokens - 66, rn.correct + 0.026, "TRIAGE\nwithout gate", color="#A65F12", fontsize=8, va="bottom", ha="center",
            linespacing=1.05)
    ax.plot(rf.tokens, rf.correct, "s", ms=5, color="#3A3A3A")
    ax.text(rf.tokens + 30, rf.correct - 0.035, "default budget\n(1024)", fontsize=8, color="#3A3A3A", va="top")
    ax.set_xlabel("Reasoning tokens per question")
    ax.set_ylabel("Correct answers (share)")
    ax.grid(True, color="#E6E6E6", lw=0.5)
    ax.set_xlim(0, 1650)
    ax.set_ylim(0.05, 0.78)
    fig.savefig(out / "budget.png")
    plt.close(fig)


def fig_synthetic(syn, out):
    """Rolling 200-query rate of changed answers in the synthetic streams: a threshold set in advance against
    audited online control; lines: mean over runs, bands: 10th to 90th percentiles."""
    names = [str(s) for s in syn["stream_names"]]
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.4), layout="constrained", sharey=True)
    for ax, sname, ttl in zip(axes, names, ["Abrupt shift at query 1,500", "Shifted bursts of 100 queries"]):
        ks = syn[f"stream|{sname}"]
        for ctrl, col, ls, lab in [("offline", GREY, "--", "threshold set in advance"), ("online", "#B8480E", "-", "audited online control")]:
            L = syn[f"{sname}|{ctrl}"].astype(float)
            Rr = np.stack([rolling(l, 200) for l in L])[:, 199:]
            x = np.arange(200, 200 + Rr.shape[1])
            ax.fill_between(x, np.quantile(Rr, 0.1, 0), np.quantile(Rr, 0.9, 0), color=col, alpha=0.12, lw=0)
            ax.plot(x, Rr.mean(0), color=col, lw=1.3, ls=ls, label=lab)
        if sname.startswith("abrupt"):
            sh = np.where(ks > 1)[0][0]
            ax.axvline(sh, color="#3A3A3A", lw=0.7)
            ax.text(sh + 40, 0.47, "shift", fontsize=7, color="#3A3A3A", va="top")
        ax.axhline(0.1, color=GREY, lw=0.7, ls=":")
        ax.set_xlabel("Position in the stream (queries)")
        ax.grid(True, color="#E6E6E6", lw=0.5)
        ax.set_xlim(0, len(ks) + 10)
        ax.set_title(ttl)
    axes[0].set_ylabel("Changed answers")
    axes[0].set_ylim(0, 0.5)
    panel_letter(axes[0], "a", dx=-0.21)
    panel_letter(axes[1], "b", dx=-0.1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(out / "synthetic.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"), help="folder with the result files (default: results/)")
    ap.add_argument("--out", default=str(ROOT / "figures"), help="output folder (default: figures/)")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    missing = [f"{f} (scripts/{script})" for f, script in NEEDS.items() if not (res / f).is_file()]
    if missing:
        sys.exit(f"{res} lacks these files; run the script named with each: {', '.join(missing)}")
    out.mkdir(parents=True, exist_ok=True)
    style()
    df2 = pd.read_csv(res / "offline_splits.csv")
    off2 = pd.read_csv(res / "offline_summary.csv").set_index(["eval", "method"])
    A2 = pd.read_csv(res / "signal_roles_summary.csv").set_index(["eval", "role", "signal"])
    fig_familiar(df2, out)
    fig_shift_risk(df2, pd.read_csv(res / "near_shift_splits.csv"), out)
    with np.load(res / "online_losses.npz", allow_pickle=False) as z:
        fig_online({k: z[k] for k in z.files}, out)
    fig_signals(A2, out)
    fig_budget(pd.read_csv(res / "accuracy_vs_budget.csv"), off2, out)
    with np.load(res / "synthetic_online.npz", allow_pickle=False) as z:
        fig_synthetic({k: z[k] for k in z.files}, out)
    print(f"Wrote six figures to {out}")


if __name__ == "__main__":
    main()
