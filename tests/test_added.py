"""The added analyses give the paper's split-level results and run from any folder."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ["tokens", "correct", "wrong", "abst", "disagree", "prem", "probes"]
TG = "TRIAGE + gate (+extended budget)"


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("added")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "added_analyses.py"), "--splits", "2", "--online-splits", "1",
                        "--settings-splits", "1", "--out", str(tmp / "res")], cwd=tmp, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    return tmp / "res"


@pytest.mark.parametrize("name, questions", [("ablation_splits", 96), ("near_shift_splits", 196)])
def test_first_splits_match_the_paper(quick_run, name, questions):
    key = ["split", "method", "eval"]
    got, ref = (pd.read_csv(d / f"{name}.csv") for d in (quick_run, ROOT / "reference"))
    got, ref = got.set_index(key)[OUTCOMES], ref[ref.split < 2].set_index(key)[OUTCOMES]
    assert len(ref) and list(got.index) == list(ref.index)
    # Probe scores are float32, so another CPU kernel can flip a decision on a question (see test_reproduce.py)
    diff = (got - ref).abs()
    one_question = pd.Series({"tokens": 1536, "probes": 24}).reindex(OUTCOMES, fill_value=1) / questions
    assert (diff <= one_question + 1e-9).all(axis=None), diff[(diff > one_question + 1e-9).any(axis=1)]
    assert (diff.max(axis=1) <= 1e-9).mean() > 0.8


def test_intervals_are_centred_on_the_mean_over_splits(quick_run):
    d = pd.read_csv(quick_run / "near_shift_splits.csv")
    rows = pd.read_csv(quick_run / "intervals_over_questions.csv")
    rows = rows[(rows["eval"] == "near shift (harder GSM8K)") & (rows.minus == "full budget")]
    assert set(rows.metric) == {"tokens", "correct", "wrong"}
    for r in rows.itertuples():
        by_split = d.pivot(index="split", columns="method", values=r.metric)
        assert r.mean == pytest.approx((by_split[r.method] - by_split[r.minus]).mean(), rel=1e-6, abs=1e-6)   # float32 means
        assert r.lo < r.mean < r.hi


def test_every_table_is_written_and_streams_charge_only_real_audits(quick_run):
    for name in ["added_summary", "over_target", "settings", "other_numbers"]:
        assert len(pd.read_csv(quick_run / f"{name}.csv")), name
    s = pd.read_csv(quick_run / "near_shift_online_summary.csv")
    audits = s.controller.str.contains("audits")
    assert len(s) == 12 and (s.audit_tokens[~audits] == 0).all() and (s.audit_tokens[audits] > 0).all()


def test_paper_numbers_behind_the_readme():
    """The README's headline claims, read from the paper's own outputs."""
    s = pd.read_csv(ROOT / "reference" / "added_summary.csv").set_index(["eval", "method"])
    near = s.loc["near shift (harder GSM8K)"]
    assert near.loc[TG, "viol"] == 0 and near.loc["static budget", "viol"] == 0.2
    n = pd.read_csv(ROOT / "reference" / "other_numbers.csv").set_index("number").value
    assert (n["MATH: wrong at 1024 tokens, right at 1536"], n["MATH: right at 1024 tokens, wrong at 1536"]) == (9, 2)
