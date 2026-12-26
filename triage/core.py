"""The TRIAGE method, exactly as used for the paper's results.

Features and probe heads (``build``, ``Heads``), the answer/abstain/continue simulator (``eval_grid``),
Learn-then-Test threshold certification (``ltt_select``, ``grid_from``), the novelty gates (``Gate2``, ``GateM``),
audited online control (``online_run``, ``online_experiment``) and one full random split (``full_split_v2``).

This is the paper's ``triage_lib.py`` minus its set-up: the path to the authors' working folder, the pickle
loader (traces now load with :func:`triage.data.load_records`) and the imports only those used. The method code
is unchanged. ``role_aurocs``, which only evaluates signals, also turns the gain and regret scores round for the
abstain decision; the paper's scripts do that afterwards.
"""
import numpy as np
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy.stats import binom
K = 64; HORIZONS = [1, 2, 4, 8]

# ---------------- data ----------------
def view(rec, T):
    """Trajectory truncated at budget T -> (regular checkpoints with t < T, final checkpoint)."""
    ck = rec["ckpts"]
    nat = [c for c in ck if c["natural"]]
    reg = [c for c in ck if not c["natural"] and c["t"] < T]
    if nat and nat[0]["t"] <= T:
        final = nat[0]; reg = [c for c in reg if c["t"] < final["t"]]
    else:
        f = [c for c in ck if not c["natural"] and c["t"] == T]
        if not f: return None
        final = f[0]
    return reg, final

def S_run(ans):
    out, prev, run = [], None, 0
    for a in ans:
        run = run + 1 if a == prev else 1; out.append(run); prev = a
    return np.array(out)

def build(recs, T):
    """Per-query arrays: labels (correct, consistent with the final answer, final correct) and features."""
    Q = []
    for r in recs:
        v = view(r, T)
        if v is None: continue
        reg, final = v; seq = reg + [final]
        Y = r["gold"]; Af = final["ans"]; fc = (Y is not None) and (Af == Y)
        H, S = [], []; prev = None; run = 0
        for c in seq:
            run = run + 1 if c["ans"] == prev else 1
            H.append(np.concatenate([c["hm"].astype(np.float32), c["ht"].astype(np.float32)]))
            S.append(np.array([c["t"]/T, c["lp_mean"], c["lp_first"], float(c["ans"] == prev), min(run, 8)/8,
                               float(c["closed"]), float(c["natural"])], dtype=np.float32))
            prev = c["ans"]
        ans = [c["ans"] for c in seq]
        corr = np.array([(Y is not None) and (a == Y) for a in ans])
        n = len(seq)
        Q.append(dict(id=r["id"], set=r["set"], level=r.get("level"), gold=Y, n_reg=len(reg), T=T,
                      t=np.array([c["t"] for c in seq]), ans=ans, H=np.stack(H), S=np.stack(S),
                      correct=corr, consist=np.array([a == Af for a in ans]), final_correct=fc,
                      conf=np.exp(np.array([c["lp_mean"] for c in seq])), runlen=S_run(ans),
                      q_vec=np.concatenate([r["q_mid"].astype(np.float32), r["q_top"].astype(np.float32)]),
                      mh=np.stack([[corr[min(j + h, n - 1)] for h in HORIZONS] for j in range(n)])))
    return Q

# ---------------- probe heads ----------------
class Heads:
    """Linear probes on PCA-reduced hidden states (two layers) plus seven scalar features.
    g: correct now; c: same as the full-budget answer; f: full budget correct; r: wrong now but full budget right;
    mh[h]: correct h checkpoints ahead (for the Re-FORC-like forecaster)."""
    def __init__(self, n_pc=48, Creg=0.5): self.n_pc, self.Creg = n_pc, Creg
    def _X(self, Qs, fit=False):
        H = np.concatenate([q["H"] for q in Qs]); S = np.concatenate([q["S"] for q in Qs])
        if fit:
            self.sc = StandardScaler().fit(H); self.pca = PCA(self.n_pc, random_state=0).fit(self.sc.transform(H))
            self.sc2 = StandardScaler().fit(np.hstack([self.pca.transform(self.sc.transform(H)), S]))
        return self.sc2.transform(np.hstack([self.pca.transform(self.sc.transform(H)), S]))
    def _lr(self, X, y):
        return ("const", float(y.mean())) if y.min() == y.max() else LogisticRegression(C=self.Creg, max_iter=2000).fit(X, y.astype(int))
    @staticmethod
    def _p(m, X): return np.full(len(X), m[1]) if isinstance(m, tuple) else m.predict_proba(X)[:, 1]
    def fit(self, Qs):
        X = self._X(Qs, fit=True)
        reg = np.concatenate([np.arange(len(q["t"])) < q["n_reg"] for q in Qs])
        y = dict(g=np.concatenate([q["correct"] for q in Qs]), c=np.concatenate([q["consist"] for q in Qs]),
                 f=np.concatenate([np.full(len(q["t"]), q["final_correct"]) for q in Qs]),
                 r=np.concatenate([(~q["correct"]) & q["final_correct"] for q in Qs]))
        self.m = {k: self._lr(X, y[k]) for k in ["g", "f"]}
        for k in ["c", "r"]: self.m[k] = self._lr(X[reg], y[k][reg])
        MH = np.concatenate([q["mh"] for q in Qs])
        self.m["mh"] = [self._lr(X[reg], MH[reg, i]) for i in range(len(HORIZONS))]
        return self
    def score(self, Qs):
        for q in Qs:
            X = self._X([q])
            for k in ["g", "c", "f", "r"]: q[k] = self._p(self.m[k], X)
            q["psi"] = np.stack([self._p(m, X) for m in self.m["mh"]], 1)
        return Qs

# ---------------- policies ----------------
def first_true(M, n): return np.where(M.any(0), M.argmax(0), n)

def eval_grid(Qs, sfun, afun, Gs, Ga, j0=2, final_abst=True, low_answers=False):
    """Simulate answer/abstain/continue for every (stop threshold, abstain threshold) pair. Shapes (nQ, Ns, Na).
    Answer at the first regular checkpoint with stop score >= lam_s; else abstain at the first one (from j0)
    with abstain score <= lam_a; else decide at the final checkpoint. low_answers: the lower rule answers instead."""
    Ns, Na, nQ = len(Gs), len(Ga), len(Qs)
    out = {k: np.zeros((nQ, Ns, Na), dtype=np.float32) for k in
           ["tokens", "correct", "wrong", "abst", "disagree", "regret", "prem", "early_ans", "early_abs", "probes"]}
    for i, q in enumerate(Qs):
        n = q["n_reg"]
        js = np.full(Ns, n) if (sfun is None or n == 0) else first_true(sfun(q)[:n, None] >= Gs[None, :], n)
        if afun is None:
            ja = np.full(Na, n); fin_ab = np.zeros(Na, bool)
        else:
            a = afun(q)
            if n > 0:
                M = a[:n, None] <= Ga[None, :]; M[:j0] = False; ja = first_true(M, n)
            else: ja = np.full(Na, n)
            fin_ab = (a[n] <= Ga) & final_abst
        JS, JA = js[:, None], ja[None, :]
        ans_e = (JS < n) & (JS <= JA); abs_e = (JA < n) & (JA < JS)
        if low_answers: ans_e = ans_e | abs_e; abs_e = np.zeros_like(abs_e)
        at_f = ~(ans_e | abs_e); abs_f = at_f & fin_ab[None, :]; ans_f = at_f & ~fin_ab[None, :]
        idx = np.where(ans_e & (JS < n), JS, np.where(ans_e | abs_e, JA, n))
        idx = np.where(ans_e & ~((JS < n) & (JS <= JA)), JA, idx)   # low_answers: answered at the lower rule's checkpoint
        idx = np.minimum(idx, n)
        c_at = q["correct"][idx]; answered = ans_e | ans_f
        out["tokens"][i] = q["t"][idx]; out["correct"][i] = answered & c_at; out["wrong"][i] = answered & ~c_at
        out["abst"][i] = abs_e | abs_f; out["disagree"][i] = ans_e & ~q["consist"][idx]
        out["regret"][i] = ans_e & ~c_at & q["final_correct"]; out["prem"][i] = (abs_e | abs_f) & q["final_correct"]
        out["early_ans"][i] = ans_e; out["early_abs"][i] = abs_e
        out["probes"][i] = np.where(idx < n, idx + 1, n)   # forced-answer probes read up to the decision
    return out

def ltt_select(out, a1, a2, delta, Gs, Ga, w_never=0.5):
    """Learn-then-Test: fixed sequence over stop thresholds (most conservative first) within each abstain threshold;
    intersection-union p-value max(p1, p2) of exact binomial tails; weighted Bonferroni across abstain thresholds
    ('never abstain' gets w_never*delta). Returns the certified pair with the fewest calibration tokens."""
    n = out["tokens"].shape[0]
    P = np.maximum(binom.cdf(out["disagree"].sum(0), n, a1), binom.cdf(out["prem"].sum(0), n, a2))
    na = len(Ga)
    w = np.array([1.0]) if na == 1 else np.where(Ga <= -1, w_never, (1 - w_never) / max((Ga > -1).sum(), 1))
    cert = np.zeros_like(P, bool)
    for ia in range(na):
        for is_ in range(len(Gs) - 1, -1, -1):
            if P[is_, ia] <= delta * w[ia]: cert[is_, ia] = True
            else: break
    if not cert.any(): return len(Gs) - 1, 0, cert
    tm = np.where(cert, out["tokens"].mean(0), np.inf); i, j = np.unravel_index(np.argmin(tm), tm.shape)
    return i, j, cert

def grid_from(Qs, sfun, n_levels=40):
    if sfun is None: return np.array([np.inf])
    v = np.concatenate([sfun(q)[:q["n_reg"]] for q in Qs if q["n_reg"] > 0])
    return np.concatenate([np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_levels))), [np.inf]])

def s_conf(q): return q["conf"]
def s_stab(q): return q["runlen"].astype(float)
def s_g(q): return q["g"]
def s_c(q): return q["c"]
def s_r(q): return 1.0 - q["r"]
def s_refc(q): return -((q["psi"] - q["g"][:, None]) / np.array(HORIZONS)[None, :]).max(1)
def s_static(q): return q["t"] / q["T"]
def a_f(q): return q["f"]
def a_g(q): return q["g"]
def a_ct(q): return q["conf"] / np.maximum(q["t"] / q["T"], 1e-3)
GA_ABST = np.array([-1.0, 0.05, 0.1, 0.2, 0.3])
GA_CT = np.array([-1.0, 0.2, 0.35, 0.5])
METHODS = {
    "static budget": (s_static, None),
    "confidence (DEER-like)": (s_conf, None),
    "answer stability (Dynasor-like)": (s_stab, None),
    "correctness probe (LYNX-like)": (s_g, None),
    "consistency probe (ThoughtCal-like)": (s_c, None),
    "regret probe": (s_r, None),
    "gain forecaster (Re-FORC-like)": (s_refc, None),
    "TRIAGE (consistency stop + success abstain)": (s_c, a_f),
    "TRIAGE-g (correctness stop + success abstain)": (s_g, a_f),
    "ablation: consistency stop + correctness abstain": (s_c, a_g),
    "Conformal-Thinking-like (dual threshold)": (s_conf, a_ct),
}

# ---------------- novelty gate ----------------
class Gate2:
    """Prompt-state novelty: Mahalanobis distance inside a PCA subspace (divided by its dimension) plus the
    standardized residual norm outside it; conformal p-value against calibration queries."""
    def __init__(self, n_pc=32): self.n_pc = n_pc
    def fit(self, Q_ref, Q_cal):
        X = np.stack([q["q_vec"] for q in Q_ref]); self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X); self.pca = PCA(min(self.n_pc, len(Q_ref) - 1), random_state=0).fit(Xs)
        Z = self.pca.transform(Xs); self.lw = LedoitWolf().fit(Z)
        r = np.linalg.norm(Xs - self.pca.inverse_transform(Z), axis=1); self.r_mu, self.r_sd = r.mean(), r.std() + 1e-6
        self.cal = self._score(Q_cal); return self
    def _score(self, Qs):
        Xs = self.sc.transform(np.stack([q["q_vec"] for q in Qs])); Z = self.pca.transform(Xs)
        res = np.linalg.norm(Xs - self.pca.inverse_transform(Z), axis=1)
        return self.lw.mahalanobis(Z) / Z.shape[1] + (res - self.r_mu) / self.r_sd
    def pval(self, Qs):
        s = self._score(Qs); return (1 + (self.cal[None, :] >= s[:, None]).sum(1)) / (len(self.cal) + 1)

# ---------------- online audited control ----------------
def outcome_single(q, sfun, afun, lam_s, lam_a, j0=2, final_abst=True):
    o = eval_grid([q], sfun, afun, np.array([lam_s]), np.array([lam_a]), j0=j0, final_abst=final_abst)
    return {k: float(v[0, 0, 0]) for k, v in o.items()}

def online_run(stream, sfun, afun, lam_s0, lam_a0, a1, a2, eta, pi, rng, gate_flags=None, ext=None, s_max=1.0, a_min=0.0, adapt=True):
    """theta in [0, 1] moves the stop threshold from the certified lam_s0 to s_max (no early answers at 1);
    theta_a moves the abstain threshold from lam_a0 down to a_min. Early answers are audited with prob. pi
    (continued to the full budget; label-free disagreement); abstentions with prob. pi (graded; needs a label)."""
    th_s = th_a = 0.0; log = []
    for i, q in enumerate(stream):
        if gate_flags is not None and gate_flags[i]:
            qq = ext[q["id"]] if (ext is not None and q["id"] in ext) else q
            o = outcome_single(qq, None, None, np.inf, -1.0); o.update(flag=1.0, audit_tokens=0.0, th_s=th_s, th_a=th_a)
            log.append(o); continue
        lam_s = lam_s0 + th_s * (s_max - lam_s0) + (1e-9 if th_s >= 1 else 0.0)
        lam_a = (lam_a0 - th_a * (lam_a0 - a_min) - (1e-9 if th_a >= 1 else 0.0)) if lam_a0 > -1 else -1.0
        o = outcome_single(q, sfun, afun, lam_s, lam_a); o.update(flag=0.0, audit_tokens=0.0)
        l1t = l2t = 0.0
        if o["early_ans"] and rng.random() < pi:
            l1t = o["disagree"] / pi; o["audit_tokens"] = float(q["t"][-1]) - o["tokens"]
        if o["abst"] and rng.random() < pi:
            l2t = o["prem"] / pi; o["audit_tokens"] += float(q["t"][-1]) - o["tokens"]
        if adapt:
            th_s = min(max(th_s + eta * (l1t - a1), 0.0), 1.0 + eta / pi)
            if lam_a0 > -1: th_a = min(max(th_a + eta * (l2t - a2), 0.0), 1.0 + eta / pi)
        else: o["audit_tokens"] = 0.0              # fixed thresholds: nothing is audited, so audits cost nothing
        o.update(th_s=th_s, th_a=th_a); log.append(o)
    return log

def online_experiment(Q_te, Q_ood, ood_ext, sfun, afun, lam_s0, lam_a0, s_max, flags_te, flags_ood, rng, n_each=600, a1=0.1, a2=0.1, eta=0.1, pi=0.2):
    """Bootstrap stream: n_each familiar queries, then n_each MATH queries; four controllers on the same stream."""
    it = rng.choice(len(Q_te), n_each); io = rng.choice(len(Q_ood), n_each)
    stream = [Q_te[i] for i in it] + [Q_ood[i] for i in io]; flags = np.r_[flags_te[it], flags_ood[io]]
    res = {}
    for name, gate, adapt in [("offline", False, False), ("online audits", False, True), ("gate", True, False), ("gate + online audits", True, True)]:
        sub = np.random.default_rng(rng.integers(1 << 31))
        log = online_run(stream, sfun, afun, lam_s0, lam_a0, a1, a2, eta, pi, sub, gate_flags=flags if gate else None, ext=ood_ext, s_max=s_max, adapt=adapt)
        res[name] = {k: np.array([o[k] for o in log]) for k in ["tokens", "correct", "wrong", "abst", "disagree", "prem", "early_ans", "audit_tokens", "flag", "th_s", "th_a"]}
    return res

# ---------------- evaluation ----------------
def summarize(o): return {k: float(v[:, 0, 0].mean()) for k, v in o.items()}

def strat_split(Q, rng, f_tr=0.45, f_ca=0.30):
    by = defaultdict(list)
    for q in Q: by[q["set"]].append(q)
    tr, ca, te = [], [], []
    for s, L in by.items():
        idx = rng.permutation(len(L)); a = int(round(f_tr * len(L))); b = a + int(round(f_ca * len(L)))
        tr += [L[k] for k in idx[:a]]; ca += [L[k] for k in idx[a:b]]; te += [L[k] for k in idx[b:]]
    return tr, ca, te

STOP_SIGNALS = {"consistency probe": lambda q: q["c"], "correctness probe": lambda q: q["g"], "regret probe (1-r)": lambda q: 1 - q["r"],
                "success forecast": lambda q: q["f"], "gain forecaster (neg. gain rate)": s_refc,
                "answer confidence": lambda q: q["conf"], "answer stability": lambda q: q["runlen"].astype(float)}
# A low predicted gain or regret is a reason to stop; a high one is a reason not to abstain, since full reasoning can
# still get the question right. So these two scores change sign for the abstain decision.
SIGN_FLIPS_FOR_ABSTAINING = {"regret probe (1-r)", "gain forecaster (neg. gain rate)"}
def role_aurocs(Qs):
    """Stop role: rank checkpoints whose answer will not change above those that will.
    Abandon role: rank queries that full reasoning gets right above those it gets wrong (checkpoints from 192 tokens on)."""
    out = {}
    y = np.concatenate([q["consist"][:q["n_reg"]] for q in Qs])
    y2 = np.concatenate([np.full(max(q["n_reg"] - 2, 0), q["final_correct"]) for q in Qs])
    for k, fn in STOP_SIGNALS.items():
        v = np.concatenate([fn(q)[:q["n_reg"]] for q in Qs]); out[("stop", k)] = roc_auc_score(y, v) if 0 < y.mean() < 1 else np.nan
        v2 = np.concatenate([fn(q)[2:q["n_reg"]] for q in Qs]) * (-1 if k in SIGN_FLIPS_FOR_ABSTAINING else 1); out[("abandon", k)] = roc_auc_score(y2, v2) if 0 < y2.mean() < 1 else np.nan
    return out

def full_split(sd, Q_id, Q_ood, ood_ext, a1=0.1, a2=0.1, delta=0.1, beta=0.05, n_pc=48, do_online=True, n_each=600, eta=0.1, pi=0.2, methods=None):
    rng = np.random.default_rng(sd)
    tr, ca, te = strat_split(Q_id, rng)
    hd = Heads(n_pc=n_pc).fit(tr); hd.score(ca); hd.score(te); hd.score(Q_ood)
    gate = Gate2(32).fit(tr, ca); fl_te, fl_ood = gate.pval(te) <= beta, gate.pval(Q_ood) <= beta
    rows, cert = [], {}
    base = {"full budget": (None, None)}; base.update(methods or METHODS)
    for name, (sf, af) in base.items():
        Gs = grid_from(ca, sf); low = af is a_ct
        Ga = (GA_CT if low else GA_ABST) if af is not None else np.array([-1.0])
        o_ca = eval_grid(ca, sf, af, Gs, Ga, final_abst=not low, low_answers=low)
        i, j, _ = ltt_select(o_ca, a1, a2, delta, Gs, Ga) if (sf is not None or af is not None) else (0, 0, None)
        cert[name] = (float(Gs[i]), float(Ga[j]))
        for tag, QQ, flags in [("ID test", te, fl_te), ("shift (MATH)", Q_ood, fl_ood)]:
            o = eval_grid(QQ, sf, af, Gs[[i]], Ga[[j]], final_abst=not low, low_answers=low)
            rows.append(dict(split=sd, method=name, eval=tag, lam_s=float(Gs[i]), lam_a=float(Ga[j]), **summarize(o)))
            if name == "TRIAGE (consistency stop + success abstain)":
                v = {k: o[k][:, 0, 0].copy() for k in o}; QQg = [q for q, fl in zip(QQ, flags) if fl]
                if QQg:
                    of = eval_grid([ood_ext.get(q["id"], q) for q in QQg], None, None, np.array([np.inf]), np.array([-1.0]))
                    for k in v: v[k][np.where(flags)[0]] = of[k][:, 0, 0]
                rows.append(dict(split=sd, method="TRIAGE + gate (+extended budget)", eval=tag, lam_s=float(Gs[i]), lam_a=float(Ga[j]),
                                 flag_rate=float(flags.mean()), **{k: float(x.mean()) for k, x in v.items()}))
    of = eval_grid(list(ood_ext.values()), None, None, np.array([np.inf]), np.array([-1.0]))
    rows.append(dict(split=sd, method="full budget (extended, 1536)", eval="shift (MATH)", **summarize(of)))
    aur = [dict(split=sd, eval=tag, role=role, signal=sig, auroc=v)
           for tag, QQ in [("ID test", te), ("shift (MATH)", Q_ood)] for (role, sig), v in role_aurocs(QQ).items()]
    onl = {}
    if do_online:
        lc, lf = cert["TRIAGE (consistency stop + success abstain)"]
        onl["TRIAGE"] = online_experiment(te, Q_ood, ood_ext, s_c, a_f, lc, lf, 1.0, fl_te, fl_ood, rng, n_each, a1, a2, eta, pi)
        ls, _ = cert["answer stability (Dynasor-like)"]
        smax = float(max(q["runlen"].max() for q in te + Q_ood)) + 1
        onl["stability"] = online_experiment(te, Q_ood, ood_ext, s_stab, None, ls, -1.0, smax, fl_te, fl_ood, rng, n_each, a1, a2, eta, pi)
    return rows, aur, onl, dict(split=sd, flag_ID=float(fl_te.mean()), flag_MATH=float(fl_ood.mean()), n_tr=len(tr), n_ca=len(ca), n_te=len(te))


# ---------------- v2: grids from training scores; gate ablation; probe counts ----------------
TRI = "TRIAGE (consistency stop + success abstain)"
NO_PROBE = {"full budget", "static budget"}   # rules that need no forced-answer probe

class GateM(Gate2):
    """Ablation: Mahalanobis distance inside the PCA subspace only (no residual term)."""
    def _score(self, Qs):
        Z = self.pca.transform(self.sc.transform(np.stack([q["q_vec"] for q in Qs])))
        return self.lw.mahalanobis(Z) / Z.shape[1]

def full_split_v2(sd, Q_id, Q_ood, ood_ext, a1=0.1, a2=0.1, delta=0.1, beta=0.05, n_pc=48, do_online=True, n_each=600,
                  eta=0.1, pi=0.2, methods=None):
    """One random split. Candidate thresholds come from the TRAINING split's scores, so the grid is fixed
    before the calibration questions are seen, as Learn-then-Test requires."""
    rng = np.random.default_rng(sd)
    tr, ca, te = strat_split(Q_id, rng)
    hd = Heads(n_pc=n_pc).fit(tr)
    for QQ in (tr, ca, te, Q_ood): hd.score(QQ)
    gates = {"gate": Gate2(32).fit(tr, ca), "gate (Mahalanobis only)": GateM(32).fit(tr, ca)}
    flags = {g: (G.pval(te) <= beta, G.pval(Q_ood) <= beta) for g, G in gates.items()}
    rows, cert, bytype = [], {}, []
    base = {"full budget": (None, None)}; base.update(methods or METHODS)
    for name, (sf, af) in base.items():
        Gs = grid_from(tr, sf); low = af is a_ct
        Ga = (GA_CT if low else GA_ABST) if af is not None else np.array([-1.0])
        o_ca = eval_grid(ca, sf, af, Gs, Ga, final_abst=not low, low_answers=low)
        i, j, _ = ltt_select(o_ca, a1, a2, delta, Gs, Ga) if (sf is not None or af is not None) else (0, 0, None)
        cert[name] = (float(Gs[i]), float(Ga[j]))
        for tag, QQ, k in [("ID test", te, 0), ("shift (MATH)", Q_ood, 1)]:
            o = eval_grid(QQ, sf, af, Gs[[i]], Ga[[j]], final_abst=not low, low_answers=low)
            if name in NO_PROBE: o["probes"][:] = 0
            rows.append(dict(split=sd, method=name, eval=tag, lam_s=float(Gs[i]), lam_a=float(Ga[j]), **summarize(o)))
            if tag == "ID test" and name in ("full budget", "consistency probe (ThoughtCal-like)", TRI):
                un = np.array([q["set"] == "gsm_unans" for q in QQ])
                for typ, msk in [("unanswerable", un), ("answerable", ~un)]:
                    bytype.append(dict(split=sd, method=name, qtype=typ, lam_a=float(Ga[j]),
                                       **{kk: float(o[kk][msk, 0, 0].mean()) for kk in ["tokens", "correct", "wrong", "abst"]}))
            if name == TRI:
                for gname, (f_te, f_ood) in flags.items():
                    fl = f_te if k == 0 else f_ood
                    v = {kk: o[kk][:, 0, 0].copy() for kk in o}
                    QQg = [q for q, f_ in zip(QQ, fl) if f_]
                    if QQg:
                        of = eval_grid([ood_ext.get(q["id"], q) for q in QQg], None, None, np.array([np.inf]), np.array([-1.0]))
                        of["probes"][:] = 0
                        for kk in v: v[kk][np.where(fl)[0]] = of[kk][:, 0, 0]
                    rows.append(dict(split=sd, method=f"TRIAGE + {gname} (+extended budget)", eval=tag, lam_s=float(Gs[i]),
                                     lam_a=float(Ga[j]), flag_rate=float(fl.mean()), **{kk: float(x.mean()) for kk, x in v.items()}))
    of = eval_grid(list(ood_ext.values()), None, None, np.array([np.inf]), np.array([-1.0])); of["probes"][:] = 0
    rows.append(dict(split=sd, method="full budget (extended, 1536)", eval="shift (MATH)", **summarize(of)))
    aur = [dict(split=sd, eval=tag, role=role, signal=sig, auroc=v)
           for tag, QQ in [("ID test", te), ("shift (MATH)", Q_ood)] for (role, sig), v in role_aurocs(QQ).items()]
    onl = {}
    if do_online:
        fl_te, fl_ood = flags["gate"]
        lc, lf = cert[TRI]
        onl["TRIAGE"] = online_experiment(te, Q_ood, ood_ext, s_c, a_f, lc, lf, 1.0, fl_te, fl_ood, rng, n_each, a1, a2, eta, pi)
        ls, _ = cert["answer stability (Dynasor-like)"]
        smax = float(max(q["runlen"].max() for q in te + Q_ood)) + 1
        onl["stability"] = online_experiment(te, Q_ood, ood_ext, s_stab, None, ls, -1.0, smax, fl_te, fl_ood, rng, n_each, a1, a2, eta, pi)
    info = dict(split=sd, n_tr=len(tr), n_ca=len(ca), n_te=len(te),
                **{f"flag_ID[{g}]": float(f[0].mean()) for g, f in flags.items()}, **{f"flag_MATH[{g}]": float(f[1].mean()) for g, f in flags.items()})
    return rows, aur, onl, info, bytype, cert
