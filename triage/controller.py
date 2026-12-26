"""A short interface to TRIAGE: fit on training and calibration questions, then answer, abstain or think longer.

    from triage import load_queries, split, TriageController
    Q = load_queries()
    train, calib, test = split(Q["familiar"], seed=0)
    ctrl = TriageController(alpha_stop=0.1, alpha_abstain=0.1).fit(train, calib)
    ctrl.evaluate(test)                                         # familiar questions
    ctrl.evaluate(Q["shift"], extended=Q["shift_extended"])     # MATH-500, gate on

Everything here calls the paper's functions in ``triage.core`` with the paper's settings, so the numbers match it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import GA_ABST, Gate2, Heads, a_f, eval_grid, grid_from, ltt_select, online_run, s_c, strat_split


def split(queries: list[dict], seed: int):
    """The paper's stratified split: 45% train, 30% calibrate, 25% test, within each question set."""
    return strat_split(queries, np.random.default_rng(seed))


@dataclass
class Decision:
    action: str            # "answer", "abstain" or "think longer" (the gate sent it to full reasoning)
    checkpoint: int        # index of the checkpoint where the decision was made
    tokens: int            # reasoning tokens spent
    answer: str | None     # the answer given; None when abstaining
    correct: bool | None   # whether that answer is right; None when abstaining


class TriageController:
    """Consistency probe decides when to answer, success forecast decides when to abstain, both thresholds
    certified together by Learn-then-Test; a novelty gate sends unfamiliar questions to full reasoning.

    alpha_stop:     target for R1, the share of questions answered early with a different answer than full reasoning
    alpha_abstain:  target for R2, the share abstained on although full reasoning would have been right
    delta:          the guarantee holds with probability at least 1 - delta over the calibration draw
    gate_level:     beta; at most this share of familiar questions is flagged, in expectation
    """

    def __init__(self, alpha_stop: float = 0.1, alpha_abstain: float = 0.1, delta: float = 0.1,
                 gate_level: float = 0.05, n_pc: int = 48, use_gate: bool = True):
        self.alpha_stop, self.alpha_abstain, self.delta = alpha_stop, alpha_abstain, delta
        self.gate_level, self.n_pc, self.use_gate = gate_level, n_pc, use_gate

    def fit(self, train: list[dict], calib: list[dict]) -> "TriageController":
        self.heads = Heads(n_pc=self.n_pc).fit(train)
        self.heads.score(train)
        self.heads.score(calib)
        self.grid_stop, self.grid_abstain = grid_from(train, s_c), GA_ABST   # fixed before calibration is seen
        out = eval_grid(calib, s_c, a_f, self.grid_stop, self.grid_abstain)
        i, j, self.certified = ltt_select(out, self.alpha_stop, self.alpha_abstain, self.delta,
                                          self.grid_stop, self.grid_abstain)
        self.lam_stop, self.lam_abstain = float(self.grid_stop[i]), float(self.grid_abstain[j])
        self.gate = Gate2(32).fit(train, calib)
        return self

    def flags(self, queries: list[dict]) -> np.ndarray:
        """True where the gate finds the question unfamiliar (conformal p-value at most gate_level)."""
        return self.gate.pval(queries) <= self.gate_level

    def _outcomes(self, queries, extended):
        self.heads.score(queries)   # the query dicts hold scores; use this controller's own
        o = eval_grid(queries, s_c, a_f, np.array([self.lam_stop]), np.array([self.lam_abstain]))
        v = {k: x[:, 0, 0].copy() for k, x in o.items()}
        flags = self.flags(queries) if self.use_gate else np.zeros(len(queries), bool)
        if flags.any():
            ext = extended or {}
            of = eval_grid([ext.get(q["id"], q) for q, f in zip(queries, flags) if f], None, None,
                           np.array([np.inf]), np.array([-1.0]))
            of["probes"][:] = 0
            for k in v:
                v[k][np.where(flags)[0]] = of[k][:, 0, 0]
        return v, flags

    def evaluate(self, queries: list[dict], extended: dict | None = None) -> dict:
        """Mean outcomes over the questions. extended maps question id to a longer-budget trace for the gate."""
        v, flags = self._outcomes(queries, extended)
        return {"tokens": float(v["tokens"].mean()), "correct": float(v["correct"].mean()),
                "wrong": float(v["wrong"].mean()), "abstain": float(v["abst"].mean()),
                "changed_answers": float(v["disagree"].mean()), "premature_abstentions": float(v["prem"].mean()),
                "probes": float(v["probes"].mean()), "flagged": float(flags.mean())}

    def decide(self, query: dict, extended: dict | None = None) -> Decision:
        """What TRIAGE does with one question."""
        v, flags = self._outcomes([query], extended)
        if flags[0]:
            q = (extended or {}).get(query["id"], query)
            return Decision("think longer", len(q["t"]) - 1, int(q["t"][-1]), q["ans"][-1], bool(q["correct"][-1]))
        tokens = int(v["tokens"][0])
        idx = int(np.searchsorted(query["t"], tokens))
        if v["abst"][0]:
            return Decision("abstain", idx, tokens, None, None)
        return Decision("answer", idx, tokens, query["ans"][idx], bool(query["correct"][idx]))

    def run_online(self, stream: list[dict], extended: dict | None = None, eta: float = 0.1,
                   audit_rate: float = 0.2, seed: int = 0, adapt: bool = True) -> pd.DataFrame:
        """Run a stream with audited online control (adapt=False keeps the certified thresholds fixed).

        Each early answer or abstention is audited with probability audit_rate: the question is continued to
        the full budget, which shows whether stopping changed the answer (no label needed) or whether the
        abstention was premature; the thresholds then move by eta. One row per question: tokens, correct,
        wrong, abst, disagree (R1 loss), prem (R2 loss), audit_tokens, flag, th_s and th_a (threshold offsets).
        """
        self.heads.score(stream)
        flags = self.flags(stream) if self.use_gate else None
        log = online_run(stream, s_c, a_f, self.lam_stop, self.lam_abstain, self.alpha_stop, self.alpha_abstain,
                         eta, audit_rate, np.random.default_rng(seed), gate_flags=flags, ext=extended,
                         s_max=1.0, adapt=adapt)
        return pd.DataFrame(log)
