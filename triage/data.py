"""Load and save reasoning traces as JSON plus NumPy arrays (nothing in these files can run code when opened).

Layout of a data folder::

    data/traces/records.json.gz    every field except the hidden states, records in a fixed order
    data/traces/hidden_mid.npy     layer-14 hidden state at each checkpoint (rows: records, then checkpoints)
    data/traces/hidden_top.npy     layer-28 hidden state at each checkpoint
    data/traces/question_mid.npy   layer-14 hidden state of each question's last prompt token
    data/traces/question_top.npy   layer-28 hidden state of the same token

``load_records`` returns the same list of dicts the paper's experiments used.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np

FORMAT = "triage-traces/1"
_CKPT_ARRAYS = {"hm": "hidden_mid", "ht": "hidden_top"}
_RECORD_ARRAYS = {"q_mid": "question_mid", "q_top": "question_top"}
_HOW_TO_FIX = ("Run from a clone of the repository (pip install -e .), or point the environment variable "
               "TRIAGE_DATA (or the data_dir argument, or a script's --data option) at the repository's data/ folder.")


def _has_traces(p: Path) -> bool:
    return (p / "traces" / "records.json.gz").is_file()


def find_data_dir(data_dir: str | os.PathLike | None = None) -> Path:
    """The data folder: data_dir if given, else $TRIAGE_DATA, else the repository's data/, else ./data."""
    if data_dir is not None:
        p = Path(data_dir)
        if _has_traces(p):
            return p
        raise FileNotFoundError(f"No traces found in {p} (expected {p / 'traces' / 'records.json.gz'}). {_HOW_TO_FIX}")
    env = os.environ.get("TRIAGE_DATA")
    if env:
        p = Path(env)
        if _has_traces(p):
            return p
        raise FileNotFoundError(f"TRIAGE_DATA is set to {p}, but no traces are there "
                                f"(expected {p / 'traces' / 'records.json.gz'}). {_HOW_TO_FIX}")
    for p in (Path(__file__).resolve().parent.parent / "data", Path.cwd() / "data"):
        if _has_traces(p):
            return p
    raise FileNotFoundError(f"Could not find the TRIAGE traces. {_HOW_TO_FIX}")


def load_records(data_dir: str | os.PathLike | None = None) -> list[dict]:
    """All traces, in the order the paper used. Hidden states are float16 vectors of length 1024."""
    d = find_data_dir(data_dir) / "traces"
    with gzip.open(d / "records.json.gz", "rt", encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format") != FORMAT:
        raise ValueError(f"{d / 'records.json.gz'} is not in format {FORMAT}")
    meta = doc["records"]
    arrays = {name: np.load(d / f"{name}.npy", allow_pickle=False)
              for name in list(_CKPT_ARRAYS.values()) + list(_RECORD_ARRAYS.values())}
    n_rec, n_ckpt = len(meta), sum(len(m["ckpts"]) for m in meta)
    for name in _CKPT_ARRAYS.values():
        if arrays[name].ndim != 2 or arrays[name].shape[0] != n_ckpt:
            raise ValueError(f"{name}.npy has shape {arrays[name].shape}; the records list {n_ckpt} checkpoints")
    for name in _RECORD_ARRAYS.values():
        if arrays[name].ndim != 2 or arrays[name].shape[0] != n_rec:
            raise ValueError(f"{name}.npy has shape {arrays[name].shape}; there are {n_rec} records")
    records, row = [], 0
    for i, m in enumerate(meta):
        r = {k: v for k, v in m.items() if k != "ckpts"}
        for key, name in _RECORD_ARRAYS.items():
            r[key] = arrays[name][i]
        ckpts = []
        for c in m["ckpts"]:
            c = dict(c)
            for key, name in _CKPT_ARRAYS.items():
                c[key] = arrays[name][row]
            row += 1
            ckpts.append(c)
        r["ckpts"] = ckpts
        records.append(r)
    return records


def load_queries(data_dir: str | os.PathLike | None = None) -> dict:
    """The question sets the paper evaluates, as per-query feature dicts (see ``triage.core.build``).

    familiar:        288 answerable + 96 unanswerable GSM8K questions, budget 1024 tokens
    shift:           96 MATH-500 questions, budget 1024 tokens
    shift_extended:  the same MATH-500 questions at 1536 tokens, keyed by question id (the gate's longer budget)
    """
    from .core import build
    recs = load_records(data_dir)
    math_recs = [r for r in recs if r["set"] == "math_shift"]
    return {"familiar": build([r for r in recs if r["set"] in ("gsm_ans", "gsm_unans")], 1024),
            "shift": build(math_recs, 1024),
            "shift_extended": {q["id"]: q for q in build(math_recs, 1536)}}


def _plain(v):
    """NumPy scalars to Python values so JSON keeps their type."""
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def save_records(records: list[dict], data_dir: str | os.PathLike) -> None:
    """Write records (as returned by load_records or made by scripts/generate_traces.py) to data_dir/traces."""
    d = Path(data_dir) / "traces"
    d.mkdir(parents=True, exist_ok=True)
    meta = []
    rows = {name: [] for name in list(_CKPT_ARRAYS.values()) + list(_RECORD_ARRAYS.values())}
    for r in records:
        m = {k: _plain(v) for k, v in r.items() if k not in _RECORD_ARRAYS and k != "ckpts"}
        m["ckpts"] = [{k: _plain(v) for k, v in c.items() if k not in _CKPT_ARRAYS} for c in r["ckpts"]]
        meta.append(m)
        for key, name in _RECORD_ARRAYS.items():
            rows[name].append(np.asarray(r[key], dtype=np.float16))
        for c in r["ckpts"]:
            for key, name in _CKPT_ARRAYS.items():
                rows[name].append(np.asarray(c[key], dtype=np.float16))
    with open(d / "records.json.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(json.dumps({"format": FORMAT, "records": meta}, separators=(",", ":")).encode("utf-8"))
    for name, vecs in rows.items():
        np.save(d / f"{name}.npy", np.stack(vecs))
