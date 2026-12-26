#!/usr/bin/env python3
"""Regenerate the reasoning traces with Qwen3-0.6B (needs torch and transformers; about 3.7 hours on two CPU cores,
minutes on a GPU). You don't need this to use the repository: the traces ship in data/traces/.

    python scripts/generate_traces.py --out regenerated                      # all 30 batches, as in the paper
    python scripts/generate_traces.py --out quick --limit-batches 1 --batch-size 2 --max-budget 128   # a smoke test
    TRIAGE_DATA=regenerated python scripts/reproduce_paper.py               # then use them

The model reasons with sampling (temperature 0.6, top-p 0.95, top-k 20, seed 1000 + batch index). Every 64 tokens,
and when it stops on its own, the answer is forced from a copy of the cache with a fixed suffix and read greedily
(at most 10 tokens); the layer-14 and layer-28 hidden states at that point are stored. Batches finished earlier are
kept in OUT/batches/ and skipped on a rerun, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from triage.data import load_records, save_records  # noqa: E402

L_MID, L_TOP = 14, 28
PROMPT_TAIL = "\nPlease reason step by step, and put your final answer within \\boxed{}."
tok = model = torch = DynamicCache = None
THINK_END = EOS_IDS = PAD = SUF_MID = SUF_NAT = None


def setup(model_name, threads):
    """Load the tokenizer and model and set the constants the generation code uses."""
    global tok, model, torch, DynamicCache, THINK_END, EOS_IDS, PAD, SUF_MID, SUF_NAT
    import torch as _torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import DynamicCache as _DynamicCache
    torch, DynamicCache = _torch, _DynamicCache
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).eval()
    except TypeError:   # transformers older than 4.56
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).eval()
    THINK_END = tok.convert_tokens_to_ids("</think>")
    EOS_IDS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    PAD = tok.pad_token_id
    SUF_MID = tok.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
                         "directly now.\n</think>\n\nThe final answer is $\\boxed{", add_special_tokens=False)
    SUF_NAT = tok.encode("\n</think>\n\nThe final answer is $\\boxed{", add_special_tokens=False)


# ---------------- generation (the paper's code) ----------------
def norm_ans(s):
    s = s.strip().replace("$", "").replace(",", "").replace("\\!", "").replace(" ", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    m = re.fullmatch(r"(-?\d+)(\.0+)?", s)
    return m.group(1) if m else s


def sample(logits, gen, temp=0.6, top_p=0.95, top_k=20):
    logits = logits / temp
    v, ix = torch.topk(logits, top_k, dim=-1)
    probs = torch.softmax(v, -1); cum = probs.cumsum(-1)
    probs = probs.masked_fill((cum - probs) > top_p, 0.0); probs = probs / probs.sum(-1, keepdim=True)
    choice = torch.multinomial(probs, 1, generator=gen).squeeze(1)
    return ix.gather(1, choice.unsqueeze(1)).squeeze(1)


def forced_pass(cache, attn, pos_last, use_nat, max_new=10):
    B = attn.shape[0]; L0 = cache.get_seq_length()
    m = max(len(SUF_MID), len(SUF_NAT))
    ids = torch.full((B, m), PAD, dtype=torch.long); am = torch.zeros((B, m), dtype=attn.dtype)
    for b in range(B):
        s = SUF_NAT if use_nat[b] else SUF_MID
        ids[b, m - len(s):] = torch.tensor(s); am[b, m - len(s):] = 1
    pos = pos_last.unsqueeze(1) + am.long().cumsum(1)
    a = torch.cat([attn, am], 1)
    out = model(input_ids=ids, attention_mask=a, position_ids=pos, past_key_values=cache, use_cache=True, output_hidden_states=True)
    hm = out.hidden_states[L_MID][:, -1].float().numpy().astype(np.float16)
    ht = out.hidden_states[L_TOP][:, -1].float().numpy().astype(np.float16)
    logits = out.logits[:, -1].float(); p = pos[:, -1]
    toks = [[] for _ in range(B)]; lps = [[] for _ in range(B)]; done = [False] * B
    for k in range(max_new):
        logp = torch.log_softmax(logits, -1); nxt = logp.argmax(-1)
        for b in range(B):
            if not done[b]:
                toks[b].append(int(nxt[b])); lps[b].append(float(logp[b, nxt[b]]))
                if "}" in tok.decode(toks[b]): done[b] = True
        if all(done) or k == max_new - 1: break
        a = torch.cat([a, torch.ones((B, 1), dtype=a.dtype)], 1); p = p + 1
        out = model(input_ids=nxt.unsqueeze(1), attention_mask=a, position_ids=p.unsqueeze(1), past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1].float()
    cache.crop(-(cache.get_seq_length() - L0))
    res = []
    for b in range(B):
        raw = tok.decode(toks[b]).split("}")[0]
        n_ans = max(1, len(lps[b]) - (1 if done[b] else 0))
        res.append(dict(ans=norm_ans(raw), raw=raw, lp_mean=float(np.mean(lps[b][:n_ans])), lp_first=float(lps[b][0]), closed=done[b]))
    return res, hm, ht


def run_batch(items, T, K=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["question"] + PROMPT_TAIL}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for it in items]
    enc = tok(prompts, return_tensors="pt", padding=True)
    attn = enc.attention_mask.clone(); pos = (attn.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache()
    out = model(input_ids=enc.input_ids, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True, output_hidden_states=True)
    q_mid = out.hidden_states[L_MID][:, -1].float().numpy().astype(np.float16)
    q_top = out.hidden_states[L_TOP][:, -1].float().numpy().astype(np.float16)
    logits = out.logits[:, -1].float(); pos_last = pos[:, -1].clone()
    recs = [dict(id=it["id"], set=it["set"], gold=it["gold"], level=it.get("level"), T=T, ckpts=[], nat_end=None, ids=[],
                 q_mid=q_mid[i], q_top=q_top[i]) for i, it in enumerate(items)]
    alive = list(range(len(items))); fin = torch.zeros(len(items), dtype=torch.bool)
    for s in range(1, T + 1):
        nxt = sample(logits, gen)
        for r, it in enumerate(alive):
            if fin[r]: continue
            t = int(nxt[r])
            if t == THINK_END or t in EOS_IDS:
                fin[r] = True; recs[it]["nat_end"] = len(recs[it]["ids"])
            else:
                recs[it]["ids"].append(t)
        feed = torch.where(fin, torch.full_like(nxt, PAD), nxt)
        attn = torch.cat([attn, (~fin).long().unsqueeze(1).to(attn.dtype)], 1); pos_last = pos_last + (~fin).long()
        out = model(input_ids=feed.unsqueeze(1), attention_mask=attn, position_ids=pos_last.unsqueeze(1), past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1].float()
        if s % K == 0 or s == T or bool(fin.all()):
            res, hm, ht = forced_pass(cache, attn, pos_last, fin.tolist())
            for r, it in enumerate(alive):
                c = dict(t=len(recs[it]["ids"]), natural=bool(fin[r]), **res[r]); c["hm"] = hm[r]; c["ht"] = ht[r]
                recs[it]["ckpts"].append(c)
            keep = [r for r in range(len(alive)) if not fin[r]]
            if not keep: break
            if len(keep) < len(alive):
                kt = torch.tensor(keep)
                cache.batch_select_indices(kt); attn = attn[kt]; pos_last = pos_last[kt]; logits = logits[kt]
                alive = [alive[r] for r in keep]; fin = fin[kt]
    for rcd in recs:
        rcd["text"] = tok.decode(rcd["ids"]); rcd["n_tokens"] = len(rcd["ids"]); del rcd["ids"]
    return recs


def schedule(qdir: Path, B: int, max_budget: int | None):
    """The paper's batch order: three answerable batches, then one unanswerable and one MATH batch, repeated."""
    ans = json.loads((qdir / "answerable.json").read_text())[:288]
    una = json.loads((qdir / "unanswerable.json").read_text())[:96]
    shf = json.loads((qdir / "shift.json").read_text())[:96]
    ab = [ans[i:i + B] for i in range(0, len(ans), B)]
    ub = [una[i:i + B] for i in range(0, len(una), B)]
    sb = [shf[i:i + B] for i in range(0, len(shf), B)]
    batches = []
    while ab or ub or sb:
        for _ in range(3):
            if ab: batches.append(("ans", ab.pop(0), 1024))
        if ub: batches.append(("una", ub.pop(0), 1024))
        if sb: batches.append(("shf", sb.pop(0), 1536))
    cap = max_budget or 10 ** 9
    return [(name, items, min(T, cap)) for name, items, T in batches]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output data folder (its traces/ folder is written at the end)")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Hugging Face id or local folder of the model")
    ap.add_argument("--questions", default=str(ROOT / "data" / "questions"), help="folder with the question sets")
    ap.add_argument("--batch-size", type=int, default=16, help="questions per batch (paper: 16)")
    ap.add_argument("--limit-batches", type=int, default=None, help="run only the first N batches")
    ap.add_argument("--max-budget", type=int, default=None, help="cap the token budget (for quick tests)")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for torch (paper: 2)")
    args = ap.parse_args()
    out = Path(args.out)
    if out.resolve() == (ROOT / "data").resolve():
        sys.exit("Refusing to overwrite the shipped traces in data/; choose another --out.")
    batches = schedule(Path(args.questions), args.batch_size, args.max_budget)[: args.limit_batches]
    print("batches:", len(batches), flush=True)
    setup(args.model, args.threads)
    t_all = time.time()
    done_dirs = []
    for bi, (name, items, T) in enumerate(batches):
        bdir = out / "batches" / f"batch_{bi:03d}_{name}"
        done_dirs.append(bdir)
        if (bdir / "traces" / "records.json.gz").is_file():
            continue
        t0 = time.time()
        with torch.no_grad():
            recs = run_batch(items, T=T, K=64, seed=1000 + bi)
        save_records(recs, bdir)
        n = sum(r["n_tokens"] for r in recs)
        acc = np.mean([r["ckpts"][-1]["ans"] == r["gold"] for r in recs]) if name != "una" else float("nan")
        print(f"[{bi + 1}/{len(batches)}] {name} T={T} tokens={n} time={time.time() - t0:.0f}s final_acc={acc:.2f} "
              f"elapsed={(time.time() - t_all) / 60:.1f}min", flush=True)
    records = [r for d in done_dirs for r in load_records(d)]
    save_records(records, out)
    print(f"wrote {len(records)} traces to {out / 'traces'}")


if __name__ == "__main__":
    main()
