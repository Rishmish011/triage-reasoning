#!/usr/bin/env python3
"""The analyses the paper adds to those of reproduce_paper.py: what each head contributes, a nearer shift, the settings
that pilot runs informed, and intervals over questions.

    python scripts/added_analyses.py                       # everything, as in the paper (about 10 minutes)
    python scripts/added_analyses.py --splits 3 --online-splits 1 --settings-splits 0        # a quick look

Writes CSV files to results/ (or --out):

    ablation_splits.csv            answer confidence in place of either of TRIAGE's two heads, on familiar questions and MATH-500
    near_shift_splits.csv          probes, gate and thresholds from GSM8K questions with at most three solution steps, used on
                                   those with four or more
    added_summary.csv              the two files above, averaged over the splits
    near_shift_online_summary.csv  streams of 1,200 of the harder questions, with and without audits (by_split: each stream)
    settings.csv                   TRIAGE with one setting changed at a time
    intervals_over_questions.csv   95% bootstrap intervals over questions: the splits share questions, and MATH-500 is the same
                                   96 questions in all of them, so agreement across splits says little about new questions
    over_target.csv                share of splits over the 0.1 risk target, and significantly over it
    other_numbers.csv              single numbers from the paper's text, rounded as there

A full run is then compared with reference/, the paper's own outputs; see reproduce_paper.py on the last digits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "scripts")) if p not in sys.path]
from reproduce_paper import TG, compare_splits, compare_tables, online_tables, summarize_splits  # noqa: E402
from triage.core import (GA_ABST, GA_CT, METHODS, NO_PROBE, TRI, Gate2, Heads, a_ct, a_f, eval_grid, grid_from,  # noqa: E402
                         ltt_select, online_run, s_c, s_conf, s_stab, s_static, strat_split)
from triage.data import load_queries  # noqa: E402

FAMILIAR, NEAR, MATH = "ID test", "near shift (harder GSM8K)", "shift (MATH)"   # test sets, named as in offline_splits.csv
OUTCOMES = ["tokens", "correct", "wrong", "abst", "disagree", "prem", "probes"]
FULL, STATIC, STAB = "full budget", "static budget", "answer stability (Dynasor-like)"
CONF, CONS, GAIN = "confidence (DEER-like)", "consistency probe (ThoughtCal-like)", "gain forecaster (Re-FORC-like)"
TRI_G = "TRIAGE-g (correctness stop + success abstain)"
STOP_CONF = "ablation: confidence stop + success abstain"
ABST_CONF = "ablation: consistency stop + confidence abstain"
GA_CONF = np.array([-1.0, 0.2, 0.35, 0.5, 0.65])     # abstain levels on answer confidence, set before any result was seen
CONTROLLERS = {FULL: (None, None), **METHODS, STOP_CONF: (s_conf, a_f)}
SETTINGS = [("as in the paper", {}), ("abstention levels without 0.3", {"levels": GA_ABST[:-1]}),
            ("equal column weights", {"w_never": 0.2}), ("24 principal components", {"n_pc": 24}),
            ("96 principal components", {"n_pc": 96}), ("logistic C = 0.1", {"Creg": 0.1}), ("logistic C = 2", {"Creg": 2.0}),
            ("abstention from 128 tokens", {"j0": 1}), ("abstention from 320 tokens", {"j0": 4})]


# ---------------- controllers ----------------
def certify(train, calib, sf, af, levels=None, j0=2, w_never=0.5):
    """The (stop, abstain) thresholds Learn-then-Test certifies on calib; candidate stop thresholds come from train."""
    if sf is None and af is None:
        return np.inf, -1.0
    low = af is a_ct
    if levels is None:
        levels = np.array([-1.0]) if af is None else GA_CT if low else GA_ABST
    Gs = grid_from(train, sf)
    o = eval_grid(calib, sf, af, Gs, levels, j0=j0, final_abst=not low, low_answers=low)
    i, j, _ = ltt_select(o, 0.1, 0.1, 0.1, Gs, levels, w_never=w_never)
    return Gs[i], levels[j]


def run(queries, sf, af, lam_s, lam_a, j0=2, probes=True):
    """Outcomes of one controller, one value per question."""
    low = af is a_ct
    o = eval_grid(queries, sf, af, np.array([lam_s]), np.array([lam_a]), j0=j0, final_abst=not low, low_answers=low)
    v = {k: o[k][:, 0, 0].copy() for k in OUTCOMES}
    if not probes:
        v["probes"][:] = 0
    return v


def with_gate(v, queries, flags, extended):
    """The same controller with the gate: flagged questions get full reasoning, on a longer trace where there is one."""
    v = {k: x.copy() for k, x in v.items()}
    if flags.any():
        full = run([extended.get(q["id"], q) for q, f in zip(queries, flags) if f], None, None, np.inf, -1.0, probes=False)
        for k in OUTCOMES:
            v[k][np.where(flags)[0]] = full[k]
    return v


class Log:
    """Collects outcomes per split and per question."""

    def __init__(self):
        self.splits, self.questions = [], []

    def add(self, split, method, test_set, queries, lam, v, flag_rate=np.nan):
        key = {"split": split, "method": method, "eval": test_set}
        self.splits.append({**key, "lam_s": float(lam[0]), "lam_a": float(lam[1]), **{k: float(v[k].mean()) for k in OUTCOMES},
                            "flag_rate": flag_rate})
        self.questions.append(pd.DataFrame({**key, "set": [q["set"] for q in queries], "id": [q["id"] for q in queries],
                                            **{k: v[k].astype(float) for k in OUTCOMES}}))


# ---------------- familiar questions and MATH-500 ----------------
def hindsight(queries):
    """Mean tokens with hindsight: if each trace stopped once its answer is final, and if it also gave up at once where
    full reasoning fails."""
    stop = np.array([q["t"][np.argmax(q["consist"])] for q in queries], float)
    first = np.array([q["t"][0] for q in queries], float)
    return stop.mean(), np.where([q["final_correct"] for q in queries], stop, first).mean()


def ablations(sd, Q, log):
    """Every controller of the paper, and two with answer confidence as one of the heads, on the paper's split sd."""
    train, calib, test = strat_split(Q["familiar"], np.random.default_rng(sd))
    heads = Heads(n_pc=48).fit(train)
    for qs in (train, calib, test, Q["shift"]):
        heads.score(qs)
    gate = Gate2(32).fit(train, calib)
    flags = {FAMILIAR: gate.pval(test) <= 0.05, MATH: gate.pval(Q["shift"]) <= 0.05}
    for m, (sf, af) in {**CONTROLLERS, ABST_CONF: (s_c, s_conf)}.items():
        lam = certify(train, calib, sf, af, levels=GA_CONF if m == ABST_CONF else None)
        for ev, qs in [(FAMILIAR, test), (MATH, Q["shift"])]:
            v = run(qs, sf, af, *lam, probes=m not in NO_PROBE)
            log.add(sd, m, ev, qs, lam, v)
            if m == TRI:
                log.add(sd, TG, ev, qs, lam, with_gate(v, qs, flags[ev], Q["shift_extended"]), float(flags[ev].mean()))
    # GSM8K traces end at 1024 tokens; extending the flagged ones that got there to 1536 would add at most 512 each
    at_limit = np.array([q["t"][-1] >= 1024 for q in test])
    return (*hindsight(test), 512.0 * (flags[FAMILIAR] & at_limit).mean())


def other_numbers(per_split, Q):
    """Single numbers from the paper's text, rounded as there."""
    stop, give_up, extra = np.array(per_split).T
    math_stop, math_give_up = hindsight(Q["shift"])
    at_1024 = np.array([q["final_correct"] for q in Q["shift"]])
    at_1536 = np.array([Q["shift_extended"][q["id"]]["final_correct"] for q in Q["shift"]])
    fixed, broken = int((~at_1024 & at_1536).sum()), int((at_1024 & ~at_1536).sum())
    return pd.DataFrame([
        ("familiar: tokens if each trace stopped once its answer is final", f"{stop.mean():.0f}"),
        ("familiar: tokens if it also gave up at once where full reasoning fails", f"{give_up.mean():.0f}"),
        ("familiar: tokens added if flagged questions got 1536 tokens, at most", f"{extra.mean():.0f}"),
        ("familiar: the same in the worst split", f"{extra.max():.0f}"),
        ("MATH: tokens if each trace stopped once its answer is final", f"{math_stop:.0f}"),
        ("MATH: tokens if it also gave up at once where full reasoning fails", f"{math_give_up:.0f}"),
        ("MATH: right at 1024 tokens", at_1024.sum()), ("MATH: right at 1536 tokens", at_1536.sum()),
        ("MATH: wrong at 1024 tokens, right at 1536", fixed), ("MATH: right at 1024 tokens, wrong at 1536", broken),
        ("MATH: sign test p of the last two", f"{binomtest(fixed, fixed + broken, 0.5).pvalue:.3f}")], columns=["number", "value"])


# ---------------- a nearer shift: from easier to harder GSM8K questions ----------------
def near_shift(sd, Q, steps, log, online):
    """Train and calibrate on questions with at most three solution steps, deploy on all with four or more; a quarter of
    each pool is unanswerable. With online, also runs four controllers on a stream of 1,200 of the harder pool."""
    rng = np.random.default_rng(1000 + sd)
    answerable = [q for q in Q["familiar"] if q["set"] == "gsm_ans"]
    unanswerable = [q for q in Q["familiar"] if q["set"] == "gsm_unans"]
    easy, hard = [q for q in answerable if steps[q["id"]] <= 3], [q for q in answerable if steps[q["id"]] >= 4]
    n_unans = round(len(easy) / 3)
    un = [unanswerable[i] for i in rng.permutation(len(unanswerable))]
    easy = [easy[i] for i in rng.permutation(len(easy))]
    a, b = len(easy) // 2, n_unans // 2
    train, calib, deploy = easy[:a] + un[:b], easy[a:] + un[b:n_unans], hard + un[n_unans:]
    heads = Heads(n_pc=48).fit(train)
    for qs in (train, calib, deploy):
        heads.score(qs)
    flags, lam = Gate2(32).fit(train, calib).pval(deploy) <= 0.05, {}
    for m, (sf, af) in CONTROLLERS.items():
        lam[m] = certify(train, calib, sf, af)
        v = run(deploy, sf, af, *lam[m], probes=m not in NO_PROBE)
        log.add(sd, m, NEAR, deploy, lam[m], v)
        if m == TRI:
            log.add(sd, TG, NEAR, deploy, lam[m], with_gate(v, deploy, flags, {}), float(flags.mean()))
    if not online:
        return None
    pick = rng.choice(len(deploy), 1200)
    stream, streams = [deploy[i] for i in pick], {}
    longest = float(max(q["runlen"].max() for q in deploy)) + 1
    for base, sf, af, m, s_max in [("TRIAGE", s_c, a_f, TRI, 1.0), ("stability", s_stab, None, STAB, longest),
                                   ("static", s_static, None, STATIC, 1.0 + 1e-6)]:
        streams[base] = {}
        for ctrl, gated, adapt in [("offline", False, False), ("online audits", False, True), ("gate", True, False),
                                   ("gate + online audits", True, True)]:
            sub = np.random.default_rng(rng.integers(1 << 31))
            steps_log = online_run(stream, sf, af, float(lam[m][0]), float(lam[m][1]), 0.1, 0.1, 0.1, 0.2, sub,
                                   gate_flags=flags[pick] if gated else None, s_max=s_max, adapt=adapt)
            streams[base][ctrl] = {k: np.array([o[k] for o in steps_log]) for k in steps_log[0]}
    return streams


# ---------------- settings that pilot runs informed ----------------
def settings(sd, Q, rows):
    """TRIAGE on the paper's split sd with one setting changed at a time."""
    train, calib, test = strat_split(Q["familiar"], np.random.default_rng(sd))
    gate, fitted = Gate2(32).fit(train, calib), None
    flags = {FAMILIAR: gate.pval(test) <= 0.05, MATH: gate.pval(Q["shift"]) <= 0.05}
    for name, change in SETTINGS:
        kw = {"levels": GA_ABST, "w_never": 0.5, "n_pc": 48, "Creg": 0.5, "j0": 2, **change}
        if fitted != (kw["n_pc"], kw["Creg"]):
            fitted = (kw["n_pc"], kw["Creg"])
            heads = Heads(n_pc=kw["n_pc"], Creg=kw["Creg"]).fit(train)
            for qs in (train, calib, test, Q["shift"]):
                heads.score(qs)
        lam = certify(train, calib, s_c, a_f, levels=kw["levels"], j0=kw["j0"], w_never=kw["w_never"])
        for ev, qs in [(FAMILIAR, test), (MATH, Q["shift"])]:
            v = run(qs, s_c, a_f, *lam, j0=kw["j0"])
            for g, vv in [("no gate", v), ("gate", with_gate(v, qs, flags[ev], Q["shift_extended"]))]:
                rows.append({"setting": name, "gate": g, "eval": ev, "abstains": int(lam[1] > -1),
                             **{k: float(vv[k].mean()) for k in OUTCOMES}})


def settings_table(rows):
    d = pd.DataFrame(rows)
    d["viol"] = ((d.disagree > 0.1) | (d.prem > 0.1)).astype(float)
    g = d.groupby(["setting", "gate", "eval"], sort=False)
    t = g[[*OUTCOMES, "viol"]].mean()
    t.insert(0, "splits_abstaining", g.abstains.sum())
    return t.reset_index()


# ---------------- intervals over questions; splits significantly over target ----------------
def interval(x, n, sets, rng, resamples):
    """Mean over splits of a per-question value x, with a 95% bootstrap interval over questions. Questions are resampled
    within their type; unanswerable ones keep their weight of a quarter. n: how many splits tested each question."""
    kinds = {"gsm_ans": 0.75, "gsm_unans": 0.25} if "gsm_ans" in sets else {"math_shift": 1.0}
    boot, mean = np.zeros(resamples), 0.0
    for kind, w in kinds.items():
        v, c = x[sets == kind], n[sets == kind].astype(float)
        idx = rng.integers(0, len(v), (resamples, len(v)))
        mean += w * (v * c).sum() / c.sum()
        boot += w * (v[idx] * c[idx]).sum(1) / c[idx].sum(1)
    return {"mean": mean, "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975))}


def intervals(splits, questions, resamples=10_000):
    """Paired differences between controllers, then the two risks under both shifts. n_lower and n_higher count the
    splits where the difference is below or above zero."""
    rng = np.random.default_rng(12345)

    def per_question(ev, method):
        d = questions[(questions["eval"] == ev) & (questions.method == method)].groupby(["set", "id"])[OUTCOMES]
        return d.mean(), d.size().to_numpy()

    rows = []
    for ev, a, b in [(FAMILIAR, TG, FULL), (FAMILIAR, TG, CONF), (FAMILIAR, TG, CONS), (FAMILIAR, TRI, STOP_CONF),
                     (FAMILIAR, TRI, TRI_G), (NEAR, TG, FULL), (NEAR, TG, CONF), (MATH, TG, FULL), (MATH, TG, TRI)]:
        (x, n), (y, _) = per_question(ev, a), per_question(ev, b)
        by_split = splits[splits["eval"] == ev].pivot(index="split", columns="method")
        for k in ["tokens", "correct", "wrong"]:
            d = by_split[k][a] - by_split[k][b]
            rows.append({"eval": ev, "method": a, "minus": b, "metric": k,
                         **interval((x[k] - y[k]).to_numpy(), n, x.index.get_level_values("set"), rng, resamples),
                         "n_lower": int((d < -1e-12).sum()), "n_higher": int((d > 1e-12).sum()), "questions": len(x)})
    for ev in [NEAR, MATH]:
        for m in [STATIC, STAB, CONF, CONS, GAIN, STOP_CONF, TRI, TG]:
            x, n = per_question(ev, m)
            for k in ["disagree", "prem"]:
                rows.append({"eval": ev, "method": m, "metric": k,
                             **interval(x[k].to_numpy(), n, x.index.get_level_values("set"), rng, resamples), "questions": len(x)})
    return pd.DataFrame(rows).astype({"n_lower": "Int64", "n_higher": "Int64"})


def over_target(splits, sizes):
    """Share of splits with R1 or R2 over 0.1, and with too many losses for a true risk of 0.1 (one-sided binomial test at
    the 5% level). sizes: how many questions a split has in each test set."""
    parts = []
    for ev, n in sizes.items():
        d = splits[splits["eval"] == ev]
        k = next(k for k in range(n + 1) if 1 - binom.cdf(k - 1, n, 0.1) <= 0.05)      # fewest losses that are significant
        losses = np.round(np.maximum(d.disagree, d.prem) * n)
        d = d.assign(over=((d.disagree > 0.1) | (d.prem > 0.1)).astype(float), significantly_over=(losses >= k).astype(float))
        parts.append(d.groupby(["eval", "method"], sort=False)[["over", "significantly_over"]].mean().reset_index())
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=60, help="random splits (paper: 60)")
    ap.add_argument("--online-splits", type=int, default=30, help="near-shift splits that also run streams (paper: 30)")
    ap.add_argument("--settings-splits", type=int, default=60, help="splits for the settings, the slowest part (paper: 60; 0 skips it)")
    ap.add_argument("--data", default=None, help="data folder (default: the repository's data/)")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output folder (default: results/)")
    args = ap.parse_args()
    out, t0 = Path(args.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    Q = load_queries(args.data)
    steps = {q["id"]: q["steps"] for q in json.loads((ROOT / "data" / "questions" / "answerable.json").read_text())}

    def each_split(what, n, step):
        for sd in range(n):
            yield step(sd)
            if (sd + 1) % 20 == 0 or sd + 1 == n:
                print(f"{what}: split {sd + 1}/{n} done, {time.time() - t0:.0f} s", flush=True)

    log = Log()
    per_split = list(each_split("ablations", args.splits, lambda sd: ablations(sd, Q, log)))
    other_numbers(per_split, Q).to_csv(out / "other_numbers.csv", index=False)
    streams = list(each_split("near shift", args.splits, lambda sd: near_shift(sd, Q, steps, log, sd < args.online_splits)))
    splits, questions = pd.DataFrame(log.splits), pd.concat(log.questions, ignore_index=True)
    abl, near = splits[splits.method.isin([STOP_CONF, ABST_CONF]) & (splits["eval"] != NEAR)], splits[splits["eval"] == NEAR]
    abl.to_csv(out / "ablation_splits.csv", index=False)
    near.to_csv(out / "near_shift_splits.csv", index=False)
    summarize_splits(pd.concat([abl, near])).reset_index().to_csv(out / "added_summary.csv", index=False)
    if args.online_splits:
        by_split, summary = online_tables({sd: s for sd, s in enumerate(streams) if s}, two_phases=False)
        by_split.to_csv(out / "near_shift_online_by_split.csv", index=False)
        summary.drop(columns=["phase", "flagged"]).to_csv(out / "near_shift_online_summary.csv", index=False)
    I = intervals(splits, questions)
    I.to_csv(out / "intervals_over_questions.csv", index=False)
    sizes = questions[(questions.method == FULL) & (questions.split == 0)].groupby("eval", sort=False).size()
    over_target(splits, sizes).to_csv(out / "over_target.csv", index=False)
    if args.settings_splits:
        rows = []
        for _ in each_split("settings", args.settings_splits, lambda sd: settings(sd, Q, rows)):
            pass
        settings_table(rows).to_csv(out / "settings.csv", index=False)

    print("\nHarder GSM8K questions, everything fitted and certified on easier ones (means over splits):")
    print(summarize_splits(near).loc[NEAR][["tokens", "correct", "wrong", "abst", "disagree", "prem", "viol"]].round(3).to_string())
    print("\nTRIAGE minus full reasoning, with 95% intervals over questions:")
    print(I[(I.method == TG) & (I.minus == FULL)][["eval", "metric", "mean", "lo", "hi"]].round(3).to_string(index=False))
    print(f"\nWrote {out} in {time.time() - t0:.0f} s.")
    if args.splits == 60 and args.online_splits == 30 and args.settings_splits in (0, 60):
        print("\nComparison with reference/ (the paper's outputs):")
        for name in ["ablation_splits", "near_shift_splits"]:
            compare_splits(out, ROOT / "reference", name)
        compare_tables(out, ROOT / "reference", ["added_summary", "near_shift_online_summary", "intervals_over_questions",
                                                 "over_target", "other_numbers"] + ["settings"] * bool(args.settings_splits))


if __name__ == "__main__":
    main()
