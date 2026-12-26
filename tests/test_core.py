"""Behaviour of the paper's building blocks on small hand-made inputs."""
import numpy as np
import pytest

from triage.core import Gate2, eval_grid, ltt_select, online_run, role_aurocs
from triage.data import load_queries


def _query():
    # three regular checkpoints and a final one; the answer settles at the final checkpoint and is wrong
    return dict(n_reg=3, T=1024, t=np.array([64, 128, 192, 256]),
                correct=np.array([False, True, True, False]), consist=np.array([False, False, False, True]),
                final_correct=False)


def test_full_budget_uses_the_final_checkpoint():
    o = eval_grid([_query()], None, None, np.array([np.inf]), np.array([-1.0]))
    assert (o["tokens"][0, 0, 0], o["correct"][0, 0, 0], o["wrong"][0, 0, 0], o["abst"][0, 0, 0]) == (256, 0, 1, 0)


def test_stop_rule_answers_at_the_first_checkpoint_over_threshold():
    stop = lambda q: np.array([0.1, 0.9, 0.95, 1.0])
    o = eval_grid([_query()], stop, None, np.array([0.5]), np.array([-1.0]))
    # answers at 128 tokens; that answer is right but differs from the full-budget answer
    assert (o["tokens"][0, 0, 0], o["correct"][0, 0, 0], o["disagree"][0, 0, 0], o["probes"][0, 0, 0]) == (128, 1, 1, 2)


def test_abstain_rule_waits_for_j0_and_abstains_below_threshold():
    abstain = lambda q: np.array([0.0, 0.0, 0.0, 0.5])
    o = eval_grid([_query()], None, abstain, np.array([np.inf]), np.array([0.1]))
    # checkpoints 0 and 1 are too early (j0 = 2); abstains at checkpoint 2, i.e. 192 tokens
    assert (o["tokens"][0, 0, 0], o["abst"][0, 0, 0], o["prem"][0, 0, 0]) == (192, 1, 0)


def _outcomes(disagree_rates, tokens, n=200):
    """n queries; at stop threshold k a share disagree_rates[k] of early answers changed."""
    ns = len(disagree_rates)
    out = {k: np.zeros((n, ns, 1), dtype=np.float32) for k in ["disagree", "prem", "tokens"]}
    for k, (r, t) in enumerate(zip(disagree_rates, tokens)):
        out["disagree"][: int(round(r * n)), k, 0] = 1
        out["tokens"][:, k, 0] = t
    return out


def test_ltt_falls_back_to_the_most_conservative_threshold():
    out = _outcomes([0.5, 0.5, 0.5], [100, 200, 300])
    i, j, cert = ltt_select(out, 0.1, 0.1, 0.1, np.array([0.2, 0.5, np.inf]), np.array([-1.0]))
    assert (i, j, cert.any()) == (2, 0, False)


def test_ltt_fixed_sequence_stops_at_the_first_failure():
    # threshold 0 alone would pass, but the sequence from the most conservative end breaks at threshold 1
    out = _outcomes([0.0, 0.3, 0.02, 0.0], [100, 200, 300, 400])
    i, j, cert = ltt_select(out, 0.1, 0.1, 0.1, np.array([0.2, 0.5, 0.8, np.inf]), np.array([-1.0]))
    assert cert[:, 0].tolist() == [False, False, True, True]
    assert (i, j) == (2, 0)


def _prompts(rng, n, shift=0.0):
    return [dict(q_vec=rng.normal(shift, 1.0, 64)) for _ in range(n)]


def test_gate_flags_about_beta_of_familiar_prompts_and_most_shifted_ones():
    rng = np.random.default_rng(0)
    rates, power = [], []
    for _ in range(100):
        g = Gate2(32).fit(_prompts(rng, 100), _prompts(rng, 100))
        rates.append((g.pval(_prompts(rng, 100)) <= 0.05).mean())
        power.append((g.pval(_prompts(rng, 20, shift=1.0)) <= 0.05).mean())
    assert 0.03 <= np.mean(rates) <= 0.06      # conformal guarantee: at most 5/101 in expectation
    assert np.mean(power) > 0.9


def test_query_sets():
    Q = load_queries()
    assert (len(Q["familiar"]), len(Q["shift"]), len(Q["shift_extended"])) == (384, 96, 96)
    assert {q["T"] for q in Q["shift"]} == {1024}
    assert {q["T"] for q in Q["shift_extended"].values()} == {1536}
    assert sum(q["set"] == "gsm_unans" for q in Q["familiar"]) == 96


def test_fixed_thresholds_pay_for_no_audits():
    # the stop rule fires at 64 tokens; finishing the trace for an audit would take 192 more
    stop = lambda q: np.array([0.9, 0.9, 0.9, 1.0])

    def run(adapt):
        return online_run([_query()] * 50, stop, None, 0.5, -1.0, 0.1, 0.1, 0.1, 0.5, np.random.default_rng(0), adapt=adapt)
    fixed, audited = run(False), run(True)
    assert [o["tokens"] for o in fixed] == [64] * 50
    assert sum(o["audit_tokens"] for o in fixed) == 0       # nothing is audited, so audits cost nothing
    assert max(o["audit_tokens"] for o in audited) == 192   # an audit finishes the trace


def _signals(solvable):
    """A question with good probes: full reasoning fixes the wrong answer (solvable) or never gets it right."""
    n, hi, lo = 4, 0.9, 0.1
    return dict(n_reg=n, final_correct=solvable, consist=np.array([False, False, True, True, True]),
                c=np.array([lo, lo, hi, hi, hi]), g=np.full(n + 1, lo), f=np.full(n + 1, hi if solvable else lo),
                r=np.full(n + 1, hi if solvable else lo), psi=np.full((n + 1, 4), hi if solvable else lo),
                conf=np.full(n + 1, 0.5), runlen=np.arange(1, n + 2))


def test_each_signal_is_scored_in_the_direction_its_decision_uses():
    auc = role_aurocs([_signals(True), _signals(False)])
    assert auc[("stop", "consistency probe")] == 1
    assert auc[("abandon", "success forecast")] == 1
    # a high predicted gain or regret means full reasoning can still get it right: a reason not to abstain
    assert auc[("abandon", "gain forecaster (neg. gain rate)")] == 1
    assert auc[("abandon", "regret probe (1-r)")] == 1
