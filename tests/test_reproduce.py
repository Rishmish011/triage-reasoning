"""The reproduction script gives the paper's split-level results and runs from any folder."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage import load_queries
from triage.core import full_split_v2

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ["tokens", "correct", "wrong", "abst", "disagree", "prem", "probes", "flag_rate"]


def test_split0_matches_the_paper_for_every_method():
    Q = load_queries()
    rows = full_split_v2(0, Q["familiar"], Q["shift"], Q["shift_extended"], do_online=False)[0]
    got = pd.DataFrame(rows).set_index(["method", "eval"])
    ref = pd.read_csv(ROOT / "reference" / "offline_splits.csv")
    ref = ref[ref.split == 0].set_index(["method", "eval"])
    assert len(ref) == 29 and set(got.index) == set(ref.index)
    got = got.loc[ref.index]
    # Probe scores are float32; their 7th digit depends on the CPU and maths library, which can flip a baseline's
    # decision on a question. TRIAGE's rows must match exactly; other rows may differ by one question of 96.
    tri = ref.index.get_level_values("method").str.startswith("TRIAGE")
    one_question = {"tokens": 1536 / 96}
    for col in OUTCOMES:
        g, r = got[col].astype(float), ref[col].astype(float)
        np.testing.assert_allclose(g[tri], r[tri], atol=1e-9, err_msg=col)
        np.testing.assert_allclose(g[~tri], r[~tri], atol=one_question.get(col, 1 / 96) + 1e-9, err_msg=col)
    for col in ["lam_s", "lam_a"]:
        np.testing.assert_allclose(got[col].astype(float), ref[col].astype(float), atol=1e-3, err_msg=col)


def test_quick_run_from_another_folder(tmp_path):
    out = tmp_path / "res"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "reproduce_paper.py"), "--splits", "2",
                        "--online-splits", "1", "--no-sensitivity", "--out", str(out)],
                       cwd=tmp_path, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    for name in ["offline_splits.csv", "offline_summary.csv", "signal_roles_summary.csv", "gate_flags.csv",
                 "by_question_type.csv", "online_summary.csv", "online_losses.npz", "paired_differences.csv",
                 "descriptives.csv", "accuracy_vs_budget.csv", "certified_thresholds.csv", "summary.md"]:
        assert (out / name).is_file(), name
    summary = pd.read_csv(out / "offline_summary.csv")
    assert summary["method"].nunique() == 15 and set(summary["eval"]) == {"ID test", "shift (MATH)"}
    with np.load(out / "online_losses.npz", allow_pickle=False) as z:
        assert z["TRIAGE|gate + online audits|prem"].shape == (1, 1200)


def test_reference_streams_charge_audits_only_to_controllers_that_audit():
    s = pd.read_csv(ROOT / "reference" / "online_summary.csv")
    audits = s.controller.str.contains("audits")
    assert (s.audit_tokens[~audits] == 0).all() and (s.audit_tokens[audits] > 0).all()
