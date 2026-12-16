"""Study G analysis against the protocol (protocols/study_g.md): the learned switch (SW50 primary, SW30 secondary) against
the reasoner ranker (R0), the history-trained ranker (L0), reasoner first (S1) and the oracle, re-parenting at 2021 and
2023, std folds; how well the classifier predicts the entailment of the test target. Same statistics as Study C.
Writes reports/study_g_comparisons.csv; report on stdout.
usage: analyze_g.py"""
import glob, gzip, os, sys, itertools, lzma, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import paths
RES = paths.RESULTS; os.makedirs(paths.REPORTS, exist_ok=True)
SW = pd.read_csv(f"{RES}/study_g/switch_ranks.csv.gz"); P = pd.read_csv(f"{RES}/study_g/predictions.csv.gz")
Cr = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/study_c/ranks/h6_*.csv.gz") if len(gzip.open(f).read(10)) > 5], ignore_index=True)
Cr = Cr[(Cr.foldset == "std") & (Cr.task == "A")]
key = ["cutoff", "ontology", "task", "i"]
q = SW[SW.regime == "SW50"][key + ["rank_R0", "rank_L0", "entailed", "kind", "h"]]
L = {"R0": q.assign(rank=q.rank_R0), "L0": q.assign(rank=q.rank_L0),
     "Oracle": q.assign(rank=np.where(q.entailed == True, q.rank_R0, q.rank_L0)),
     "S1": Cr[Cr.regime == "S1"][key + ["rank"]].merge(q[key + ["entailed"]], on=key),
     "SW50": SW[SW.regime == "SW50"], "SW30": SW[SW.regime == "SW30"]}
for k in L: L[k] = L[k].assign(rr=1 / L[k]["rank"], h1=L[k]["rank"] <= 1, h10=L[k]["rank"] <= 10)
D = pickle.loads(lzma.decompress(open(os.path.join(paths.DATA, "studyB.pkl.xz"), "rb").read()))
CL = {}
for C in D["cuts"]:
    G = D["graphs"][C]; names = sorted(G); ids = {n: set(G[n]["ids"]) for n in names}; E = {n: {(G[n]["ids"][a], G[n]["ids"][b]) for a, b in G[n]["isa"]} for n in names}; par = {n: n for n in names}
    def f(x):
        while par[x] != x: x = par[x]
        return x
    for a, b in itertools.combinations(names, 2):
        if max(len(ids[a] & ids[b]) / max(1, min(len(ids[a]), len(ids[b]))), len(E[a] & E[b]) / max(1, min(len(E[a]), len(E[b])))) >= 0.20: par[f(a)] = f(b)
    CL[C] = {n: f(n) for n in names}
def boot(d, groups, B=4000):
    r = np.random.default_rng(0); u = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in u}
    return np.percentile([np.mean(np.concatenate([d[idx[g]] for g in r.choice(u, len(u))])) for _ in range(B)], [2.5, 97.5]), len(u)
OUT = []
def cmp(C, view, a, b, an, bn, metric="rr"):
    nq = a.groupby("ontology").i.nunique(); keep = nq[nq >= 10].index
    pa = a[a.ontology.isin(keep)].groupby("ontology")[metric].mean(); pb = b[b.ontology.isin(keep)].groupby("ontology")[metric].mean(); d = (pa - pb).dropna()
    if len(d) < 3: return None
    (lo, hi), _ = boot(d.values, np.array(d.index)); g = np.array([CL[C][o] for o in d.index]); (clo, chi), ncl = boot(d.values, g)
    cl = f"; cluster CI ({ncl}) {clo:+.3f}..{chi:+.3f}" if ncl >= 8 else f"; {ncl} clusters (too few)"
    print(f"  {C[:4]} {view:15s} {metric:3s} {an} vs {bn}: {pa[d.index].mean():.3f} vs {pb[d.index].mean():.3f}, wins {int((d > 0).sum())}/{len(d)}, mean {d.mean():+.3f}, CI {lo:+.3f}..{hi:+.3f}{cl}")
    r = dict(cutoff=C, view=view, metric=metric, a=an, b=bn, a_val=pa[d.index].mean(), b_val=pb[d.index].mean(), n=len(d), wins=int((d > 0).sum()), mean=d.mean(), ci_lo=lo, ci_hi=hi, n_clusters=ncl, cl_lo=clo if ncl >= 8 else None, cl_hi=chi if ncl >= 8 else None)
    OUT.append(r); return r
def V(d):
    return {"A all": d, "A entailed": d[d.entailed == True], "A not entailed": d[d.entailed == False]}
nL0 = Cr[Cr.regime == "L0"].groupby("cutoff").size()
print("== Study G: learned switch between reasoner (R0) and history-trained ranker (L0), re-parenting, std folds")
for C in sorted(SW.cutoff.unique()):
    print(f"  {C[:4]}: {len(q[q.cutoff == C])} of {nL0.get(C, 0)} Study C queries have switch features")
    p = P[P.cutoff == C]
    per = [roc_auc_score(g.entailed, g.p) for _, g in p.groupby("ontology") if g.entailed.nunique() == 2 and len(g) >= 10]
    print(f"  {C[:4]} entailment prediction: pooled AUC {roc_auc_score(p.entailed, p.p):.3f}; mean per-ontology AUC {np.mean(per):.3f} ({len(per)} ontologies); "
          f"share entailed {p.entailed.mean():.3f}; sent to reasoner: SW50 {(p.p >= .5).mean():.3f}, SW30 {(p.p >= .3).mean():.3f}")
crit = {}
for C in sorted(SW.cutoff.unique()):
    for s in ["SW50", "SW30"]:
        a = {v: L[s][L[s].cutoff == C] for v in ["x"]}["x"]
        r1 = cmp(C, "A all", a, L["R0"][L["R0"].cutoff == C], s, "R0"); r2 = cmp(C, "A all", a, L["L0"][L["L0"].cutoff == C], s, "L0")
        r3 = cmp(C, "A not entailed", V(a)["A not entailed"], V(L["L0"][L["L0"].cutoff == C])["A not entailed"], s, "L0")
        cmp(C, "A entailed", V(a)["A entailed"], V(L["R0"][L["R0"].cutoff == C])["A entailed"], s, "R0")
        cmp(C, "A all", a, L["S1"][L["S1"].cutoff == C], s, "S1"); cmp(C, "A all", a, L["Oracle"][L["Oracle"].cutoff == C], s, "Oracle")
        for m in ["h1", "h10"]: cmp(C, "A all", a, L["L0"][L["L0"].cutoff == C], s, "L0", m)
        crit[(C, s)] = bool(r1 and r2 and r3 and r1["ci_lo"] > 0 and r2["ci_lo"] > 0 and r3["ci_lo"] > -0.01)
    for s in ["R0", "L0", "S1", "Oracle"]:
        d = L[s][L[s].cutoff == C]; nq = d.groupby("ontology").i.nunique(); keep = nq[nq >= 10].index
        print(f"  {C[:4]} level {s:6s}: all {d[d.ontology.isin(keep)].groupby('ontology').rr.mean().mean():.3f}, not entailed {V(d)['A not entailed'][lambda x: x.ontology.isin(keep)].groupby('ontology').rr.mean().mean():.3f}")
print("\n== Criterion (beats R0 and L0 on all edits; non-entailed lower bound vs L0 above -0.01):", crit)
print("   Supported (SW50 at both cutoffs):", all(crit[(C, "SW50")] for C in sorted(SW.cutoff.unique())))
pd.DataFrame(OUT).to_csv(os.path.join(paths.REPORTS, "study_g_comparisons.csv"), index=False)
