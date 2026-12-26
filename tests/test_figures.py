"""The figure script draws every figure from saved results, and the synthetic check behaves as the theorem says."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ["familiar.png", "shift_risk.png", "online.png", "signals.png", "budget.png", "synthetic.png"]


def test_figures_from_the_paper_outputs(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--results", str(ROOT / "reference"),
                        "--out", str(tmp_path)], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    for name in FIGURES:
        assert (tmp_path / name).stat().st_size > 20_000, name


def test_missing_results_name_the_script_that_makes_them(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--results", str(tmp_path), "--out", str(tmp_path)],
                       cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "Traceback" not in r.stderr
    assert "near_shift_splits.csv (scripts/added_analyses.py)" in r.stderr
    assert "synthetic_online.npz (scripts/synthetic_check.py)" in r.stderr


def test_figures_ignore_local_matplotlib_settings(tmp_path):
    import matplotlib.image as mpimg
    import numpy as np
    (tmp_path / "rc").mkdir()
    (tmp_path / "rc" / "matplotlibrc").write_text("font.family: serif\nlines.linewidth: 5\naxes.grid: True\n")
    outs = {}
    for name, rc in [("local", tmp_path / "rc"), ("default", tmp_path / "no-rc")]:
        outs[name] = tmp_path / name
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--results", str(ROOT / "reference"),
                            "--out", str(outs[name])], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                           env={**os.environ, "MATPLOTLIBRC": str(rc)})
        assert r.returncode == 0, r.stderr[-3000:]
    for fig in FIGURES:
        a, b = mpimg.imread(outs["local"] / fig), mpimg.imread(outs["default"] / fig)
        assert a.shape == b.shape and np.array_equal(a, b), fig


def test_synthetic_check_keeps_online_risk_within_the_bound(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "synthetic_check.py"), "--runs", "10", "--out", str(tmp_path)],
                       cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((tmp_path / "synthetic_summary.json").read_text())
    assert len(s["streams"]) == 2
    for stream in s["streams"].values():
        assert stream["offline"] > 0.15                 # a threshold set in advance breaks under the shift
        assert stream["online"] <= s["bound"]           # audited control stays within the expectation bound
    assert (tmp_path / "synthetic_online.npz").is_file()
