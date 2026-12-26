"""Regenerating the question sets and the traces (opt-in: these need a network connection or PyTorch).

    TRIAGE_NETWORK_TESTS=1 pytest tests/test_regenerate.py          # rebuild the question sets from GSM8K and MATH-500
    TRIAGE_MODEL=Qwen/Qwen3-0.6B pytest tests/test_regenerate.py    # a two-question trace run (needs torch, transformers)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from triage.data import load_records

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("TRIAGE_NETWORK_TESTS"), reason="set TRIAGE_NETWORK_TESTS=1 to download the datasets")
def test_build_datasets_gives_the_shipped_questions(tmp_path):
    pytest.importorskip("huggingface_hub")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_datasets.py"), "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    for name in ["answerable", "unanswerable", "shift"]:
        got = json.loads((tmp_path / f"{name}.json").read_text())
        want = json.loads((ROOT / "data" / "questions" / f"{name}.json").read_text())
        assert got == want, name


@pytest.mark.skipif(not os.environ.get("TRIAGE_MODEL"), reason="set TRIAGE_MODEL to a Qwen3-0.6B id or local folder")
def test_generate_traces_writes_loadable_traces(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_traces.py"), "--model", os.environ["TRIAGE_MODEL"],
                        "--out", str(tmp_path), "--limit-batches", "1", "--batch-size", "2", "--max-budget", "128"],
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    recs = load_records(tmp_path)
    shipped = json.loads((ROOT / "data" / "questions" / "answerable.json").read_text())
    assert [x["id"] for x in recs] == [q["id"] for q in shipped[:2]]
    for rec in recs:
        assert rec["T"] == 128 and 1 <= len(rec["ckpts"]) <= 2
        assert [c["t"] for c in rec["ckpts"]] == sorted(c["t"] for c in rec["ckpts"])
        assert rec["ckpts"][-1]["t"] <= 128 and rec["n_tokens"] <= 128
        assert rec["q_mid"].shape == (1024,) and rec["ckpts"][0]["hm"].dtype == np.float16
