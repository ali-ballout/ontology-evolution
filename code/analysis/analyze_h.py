"""Study H analysis against the protocol (protocols/study_h.md): each language model's order of the tuned ranker's top 20
against the ranker's own order. (1) Gain on edits made after the training data of Haiku 4.5 and Opus 4.6 (2023, 3y+);
(2) memorisation test: at 2023, (Haiku 5.5 gain - Haiku 4.5 gain) on 3y+ minus the same on 1y; (3) levels per bin.
Inputs: results/study_h/queries.csv.gz and results/study_h/responses_<model>.jsonl. Writes reports/study_h_comparisons.csv.
usage: analyze_h.py"""
import glob, json, os, re, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import paths
RES = os.path.join(paths.RESULTS, "study_h"); NAMES = {"haiku45": "Haiku 4.5", "opus46": "Opus 4.6", "haiku55": "Haiku 5.5"}
Q = pd.read_csv(os.path.join(RES, "queries.csv.gz")); Q = Q[Q.n_correct > 0].copy()
R = {}
for f in sorted(glob.glob(os.path.join(RES, "responses_*.jsonl"))):
    m = os.path.basename(f)[10:-6]; R[m] = {}
    for l in open(f, encoding="utf8"):
        if l.strip(): x = json.loads(l); R[m][x["id"]] = (x.get("status", "succeeded"), x.get("answer"))
MODELS = [m for m in NAMES if m in R]
def order(ans, n):
    seen = []
    for t in re.findall(r"\d+", ans or ""):
        k = int(t)
        if 1 <= k <= n and k not in seen: seen.append(k)
    return seen + [k for k in range(1, n + 1) if k not in seen], len(seen) > 0
def first(od, corr):
    for p, k in enumerate(od, 1):
        if k in corr: return p
    return None
rows = []
for r in Q.itertuples():
    corr = {int(x) for x in str(r.correct_pos).split("|") if x and x != "nan"}
    for m in ["ranker"] + MODELS:
        if m == "ranker": od, ok, st = list(range(1, r.n_cand + 1)), True, "succeeded"
        else:
            st, ans = R[m].get(r.qid, ("missing", None)); od, ok = order(ans if st == "succeeded" else None, r.n_cand)
        p = first(od, corr)
        rows.append(dict(qid=r.qid, cutoff=r.cutoff, ontology=r.ontology, task=r.task, h=r.h, model=m, status=st, parsed=ok,
                         rr=0.0 if p is None else 1 / p, h1=float(p == 1), h5=float(p is not None and p <= 5)))
M = pd.DataFrame(rows)
W = M.pivot_table(index=["qid", "cutoff", "ontology", "task", "h"], columns="model", values=["rr", "h1", "h5"]).reset_index()
W.columns = ["_".join(c).strip("_") for c in W.columns]
for m in MODELS:
    for k in ["rr", "h1", "h5"]: W[f"g_{k}_{m}"] = W[f"{k}_{m}"] - W[f"{k}_ranker"]
def boot(d, B=4000):
    r = np.random.default_rng(0); return np.percentile([r.choice(d, len(d)).mean() for _ in range(B)], [2.5, 97.5])
def per_ont(g, col, nmin=10):
    po = g.groupby("ontology").agg(n=("qid", "size"), d=(col, "mean")); return po[po.n >= nmin].d
OUT = []
print("== Study H: language models reordering the tuned ranker's top 20")
print(f"  queries with a correct class: {len(Q)}")
for m in MODELS:
    a = M[M.model == m]; print(f"  {NAMES[m]}: succeeded {(a.status == 'succeeded').mean():.3f}; answers with a valid number {a[a.status == 'succeeded'].parsed.mean():.3f}")
print("\n== (3) Reciprocal rank per bin, mean over ontologies with >= 10 queries (ranker, then each model)")
for (C, t, h), g in W.groupby(["cutoff", "task", "h"]):
    vals = [per_ont(g, f"rr_{m}").mean() for m in ["ranker"] + MODELS]
    print(f"  {C[:4]} {t} {h:3s}: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(["ranker"] + [NAMES[m] for m in MODELS], vals)) + f" ({len(per_ont(g, 'rr_ranker'))} ontologies, {len(g)} queries)")
print("\n== (1) Gain over the ranker on edits made after the training data of Haiku 4.5 and Opus 4.6 (2023, 3y+)")
for t in "AB":
    g = W[(W.cutoff == "2023-07-01") & (W.h == "3y+") & (W.task == t)]
    for m in MODELS:
        for k in ["rr", "h1", "h5"]:
            d = per_ont(g, f"g_{k}_{m}"); lo, hi = boot(d.values)
            print(f"  {t} {NAMES[m]:9s} {k:2s}: {d.mean():+.3f}, CI {lo:+.3f}..{hi:+.3f}, wins {int((d > 0).sum())}/{len(d)}")
            OUT.append(dict(analysis="after cutoff (2023 3y+)", task=t, model=m, metric=k, mean=d.mean(), ci_lo=lo, ci_hi=hi, n=len(d)))
print("\n== (2) Memorisation test at 2023: (Haiku 5.5 gain - Haiku 4.5 gain) on 3y+ minus the same on 1y (primary)")
if {"haiku45", "haiku55"} <= set(MODELS):
    for t in "AB":
        g = W[(W.cutoff == "2023-07-01") & (W.task == t)].assign(dd=lambda d: d.g_rr_haiku55 - d.g_rr_haiku45)
        late, early = per_ont(g[g.h == "3y+"], "dd", 5), per_ont(g[g.h == "1y"], "dd", 5); j = pd.concat([late, early], axis=1, keys=["late", "early"]).dropna()
        diff = j.late - j.early; lo, hi = boot(diff.values)
        print(f"  {t}: difference on 3y+ {j.late.mean():+.3f}, on 1y {j.early.mean():+.3f}; memorisation estimate {diff.mean():+.3f}, CI {lo:+.3f}..{hi:+.3f} ({len(diff)} ontologies)")
        OUT.append(dict(analysis="memorisation (primary)", task=t, model="haiku55-haiku45", metric="rr", mean=diff.mean(), ci_lo=lo, ci_hi=hi, n=len(diff), late=j.late.mean(), early=j.early.mean()))
print("\n== Secondary: each model's gain on 3y+ minus its gain on 1y (2023)")
for t in "AB":
    g = W[(W.cutoff == "2023-07-01") & (W.task == t)]
    for m in MODELS:
        late, early = per_ont(g[g.h == "3y+"], f"g_rr_{m}", 5), per_ont(g[g.h == "1y"], f"g_rr_{m}", 5); j = pd.concat([late, early], axis=1, keys=["late", "early"]).dropna()
        diff = j.late - j.early; lo, hi = boot(diff.values)
        print(f"  {t} {NAMES[m]:9s}: gain on 3y+ {j.late.mean():+.3f}, on 1y {j.early.mean():+.3f}, difference {diff.mean():+.3f}, CI {lo:+.3f}..{hi:+.3f} ({len(diff)} ontologies)")
        OUT.append(dict(analysis="late minus early", task=t, model=m, metric="rr", mean=diff.mean(), ci_lo=lo, ci_hi=hi, n=len(diff), late=j.late.mean(), early=j.early.mean()))
pd.DataFrame(OUT).to_csv(os.path.join(paths.REPORTS, "study_h_comparisons.csv"), index=False)
