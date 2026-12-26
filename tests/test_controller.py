"""The short interface reproduces the paper's numbers and keeps its state to itself."""
import numpy as np
import pytest

from triage import load_queries
from triage.controller import TriageController, split

# The paper's results for TRIAGE on two random splits (values from its offline_splits.csv).
# Split 0 certifies no abstention; split 1 certifies abstaining below a success forecast of 0.1.
PAPER = {
    0: dict(lam_stop=0.952416867781908, lam_abstain=-1.0,
            familiar=dict(tokens=650.7604370117188, correct=0.5416666865348816, wrong=0.4583333432674408, abstain=0.0,
                          changed_answers=0.0416666679084301, premature_abstentions=0.0),
            familiar_gate=dict(tokens=657.4270629882812, flagged=0.0416666666666666),
            shift=dict(tokens=786.6666870117188, correct=0.4791666567325592, abstain=0.0),
            shift_gate=dict(tokens=1365.8125, correct=0.5625, wrong=0.4375, flagged=0.96875)),
    1: dict(lam_stop=0.8580144047737122, lam_abstain=0.1,
            familiar=dict(tokens=413.59375, correct=0.53125, wrong=0.1875, abstain=0.28125,
                          changed_answers=0.0, premature_abstentions=0.020833333954215),
            familiar_gate=dict(tokens=413.59375, flagged=0.0104166666666666),
            shift=dict(tokens=496.0, correct=0.3020833432674408, abstain=0.4270833432674408),
            shift_gate=dict(tokens=1333.1458740234375, correct=0.5416666865348816, wrong=0.4375, flagged=0.9375)),
}


@pytest.fixture(scope="module")
def Q():
    return load_queries()


def _check(got, want):
    for k, v in want.items():
        assert got[k] == pytest.approx(v, abs=1e-9), k


@pytest.mark.parametrize("seed", [0, 1])
def test_matches_the_paper(Q, seed):
    want = PAPER[seed]
    train, calib, test = split(Q["familiar"], seed)
    assert (len(train), len(calib), len(test)) == (173, 115, 96)
    ctrl = TriageController(use_gate=False).fit(train, calib)
    # thresholds are quantiles of float32 probe scores, which differ in the 7th digit between CPU kernels
    # (bit-exact with OPENBLAS_CORETYPE=Nehalem); the decisions below must not
    assert (ctrl.lam_stop, ctrl.lam_abstain) == pytest.approx((want["lam_stop"], want["lam_abstain"]), abs=1e-5)
    _check(ctrl.evaluate(test), want["familiar"])
    _check(ctrl.evaluate(Q["shift"]), want["shift"])
    gated = TriageController().fit(train, calib)
    _check(gated.evaluate(test), want["familiar_gate"])
    _check(gated.evaluate(Q["shift"], extended=Q["shift_extended"]), want["shift_gate"])


def test_controllers_do_not_share_scores(Q):
    # the query dicts carry probe scores; a second controller must not change what the first one reports
    train0, calib0, test0 = split(Q["familiar"], 0)
    train1, calib1, _ = split(Q["familiar"], 1)
    a = TriageController(use_gate=False).fit(train0, calib0)
    TriageController(use_gate=False).fit(train1, calib1).evaluate(test0)
    _check(a.evaluate(test0), PAPER[0]["familiar"])


def test_decisions_add_up_to_the_evaluation(Q):
    train, calib, test = split(Q["familiar"], 1)
    ctrl = TriageController().fit(train, calib)
    ds = [ctrl.decide(q) for q in test]
    assert {d.action for d in ds} <= {"answer", "abstain", "think longer"}
    assert all((d.answer is None) == (d.action == "abstain") for d in ds)
    ev = ctrl.evaluate(test)
    assert np.mean([d.tokens for d in ds]) == pytest.approx(ev["tokens"], abs=1e-4)
    assert np.mean([d.action == "abstain" for d in ds]) == pytest.approx(ev["abstain"], abs=1e-6)
    assert np.mean([bool(d.correct) for d in ds]) == pytest.approx(ev["correct"], abs=1e-6)
    flags = ctrl.flags(Q["shift"])
    flagged = [ctrl.decide(q, extended=Q["shift_extended"]) for q, f in zip(Q["shift"], flags) if f]
    assert flagged and all(d.action == "think longer" and d.tokens <= 1536 for d in flagged)


def test_audits_lower_premature_abstention_after_the_shift(Q):
    train, calib, test = split(Q["familiar"], 1)
    ctrl = TriageController(use_gate=False).fit(train, calib)
    rng = np.random.default_rng(0)
    stream = [test[i] for i in rng.choice(len(test), 600)] + [Q["shift"][i] for i in rng.choice(len(Q["shift"]), 600)]
    fixed = ctrl.run_online(stream, adapt=False, seed=0)
    audited = ctrl.run_online(stream, adapt=True, seed=0)
    assert len(fixed) == len(audited) == 1200
    assert audited["prem"][600:].mean() < fixed["prem"][600:].mean()
