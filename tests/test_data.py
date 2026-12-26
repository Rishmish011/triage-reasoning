"""The shipped traces load into exactly the records the paper used, and bad inputs fail loudly."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from triage.data import find_data_dir, load_records, save_records

QUESTIONS = Path(__file__).resolve().parents[1] / "data" / "questions"


def test_counts():
    recs = load_records()
    assert len(recs) == 480
    by_set = {}
    for r in recs:
        by_set[r["set"]] = by_set.get(r["set"], 0) + 1
    assert by_set == {"gsm_ans": 288, "gsm_unans": 96, "math_shift": 96}
    assert sum(len(r["ckpts"]) for r in recs) == 7353


def test_array_fields_are_float16_vectors():
    r = load_records()[0]
    for a in (r["q_mid"], r["q_top"], r["ckpts"][0]["hm"], r["ckpts"][0]["ht"]):
        assert a.dtype == np.float16 and a.shape == (1024,)


def test_first_record_matches_the_original_trace():
    # values read from the original trace file of the paper's run
    r = load_records()[0]
    assert (r["id"], r["set"], r["gold"], r["level"], r["T"], r["nat_end"], r["n_tokens"]) == (
        "gsm1101", "gsm_ans", "16", None, 1024, 658, 658)
    assert r["text"].startswith("<think>\nOkay, let's see. So, the problem says that Amber, Micah, and Ahito ran")
    c = r["ckpts"][0]
    assert (c["t"], c["natural"], c["ans"], c["raw"], c["closed"]) == (64, False, "24", "24", True)
    assert c["lp_mean"] == -0.9915562570095062
    assert c["lp_first"] == -0.8397464156150818


def test_hidden_states_line_up_with_their_checkpoints():
    # values read from the original trace files; an off-by-one in the rows changes them
    recs = load_records()
    assert recs[0]["ckpts"][0]["hm"][:3].tolist() == [2.453125, 4.75, 0.072265625]
    assert recs[0]["ckpts"][1]["ht"][:3].tolist() == [2.65625, 25.0, -1.4140625]
    last = recs[-1]
    assert last["id"] == "mathtest_number_theory_1172.json" and len(last["ckpts"]) == 24
    assert last["ckpts"][-1]["ht"][:3].tolist() == [1.2578125, 29.25, -1.4921875]
    assert last["q_top"][:3].tolist() == [2.46875, -72.5, 0.2275390625]


def test_question_files_are_lists_of_questions_with_ids():
    for f in sorted(QUESTIONS.glob("*.json")):      # the notebook reads every file in the folder this way
        assert all({"id", "set", "question", "gold"} <= set(q) for q in json.loads(f.read_text())), f.name


def test_solution_steps_split_the_answerable_questions_as_in_the_paper():
    steps = {q["id"]: q["steps"] for q in json.loads((QUESTIONS / "answerable.json").read_text())}
    used = [steps[r["id"]] for r in load_records() if r["set"] == "gsm_ans"]
    assert (sum(n <= 3 for n in used), sum(n >= 4 for n in used)) == (141, 147)   # easier and harder questions


def test_missing_folder_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="TRIAGE_DATA"):
        load_records(tmp_path / "nowhere")


def test_environment_variable_is_used(tmp_path, monkeypatch):
    save_records(load_records()[:2], tmp_path)
    monkeypatch.setenv("TRIAGE_DATA", str(tmp_path))
    assert len(load_records()) == 2   # the full set has 480


def test_bad_environment_variable_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGE_DATA", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="TRIAGE_DATA"):
        load_records()


def test_mismatched_arrays_are_rejected(tmp_path):
    shutil.copytree(find_data_dir() / "traces", tmp_path / "traces")
    h = np.load(tmp_path / "traces" / "hidden_mid.npy")
    np.save(tmp_path / "traces" / "hidden_mid.npy", h[:-1])
    with pytest.raises(ValueError, match="hidden_mid"):
        load_records(tmp_path)


def test_save_then_load_is_lossless(tmp_path):
    recs = load_records()[:5]
    save_records(recs, tmp_path)
    back = load_records(tmp_path)
    assert len(back) == 5
    for a, b in zip(recs, back):
        assert set(a) == set(b)
        assert len(a["ckpts"]) == len(b["ckpts"])
        for k in a:
            if k == "ckpts":
                for ca, cb in zip(a["ckpts"], b["ckpts"]):
                    assert set(ca) == set(cb)
                    for kk in ca:
                        if isinstance(ca[kk], np.ndarray):
                            np.testing.assert_array_equal(ca[kk], cb[kk])
                        else:
                            assert ca[kk] == cb[kk] and type(ca[kk]) is type(cb[kk])
            elif isinstance(a[k], np.ndarray):
                np.testing.assert_array_equal(a[k], b[k])
            else:
                assert a[k] == b[k]
