"""Study G (protocols/study_g.md): a learned switch between the reasoner ranker (R0) and the history-trained ranker (L0).
Per std fold at 2021 and 2023, a LightGBM classifier is trained on the training ontologies' own-namespace history edits
(features on the r1 snapshot, label = new parent entailed by r1) and predicts, for each test re-parenting query (features
on the cutoff snapshot), whether its next parent is entailed. The switch takes R0's rank when the probability is at least
the threshold, otherwise L0's. Writes results/study_g/switch_ranks.csv.gz and results/study_g/predictions.csv.gz.
usage: switch.py"""
import os, sys, glob, gzip, lzma, pickle
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import paths

FEATS = ["n_asserted", "n_inferred_direct", "n_unmaterialised", "n_redundant", "ancestor_gap", "n_children",
         "rel_out", "rel_in", "depth", "name_words", "ont_unmaterialised_share", "ont_rel_density", "ont_log_classes"]
THRESHOLDS = {"SW50": 0.5, "SW30": 0.3}


class Snapshot:
    """Graph and HermiT hierarchy of one ontology at one snapshot, with per-class features."""

    def __init__(self, g, hier):
        self.ids = list(g["ids"]); self.names = list(g["names"]); self.idx = {c: i for i, c in enumerate(self.ids)}
        n = len(self.ids); self.par = [[] for _ in range(n)]; self.chi = [[] for _ in range(n)]
        for a, b in np.asarray(g["isa"]).reshape(-1, 2):
            self.par[a].append(b); self.chi[b].append(a)
        self.rel_out = np.zeros(n, int); self.rel_in = np.zeros(n, int)
        for a, b in np.asarray(g["rel"]).reshape(-1, 2):
            self.rel_out[a] += 1; self.rel_in[b] += 1
        self.hier = hier
        # depth: shortest asserted path from a root (class without asserted parents)
        depth = np.full(n, -1); frontier = [i for i in range(n) if not self.par[i]]
        for i in frontier: depth[i] = 0
        while frontier:
            nxt = []
            for i in frontier:
                for c in self.chi[i]:
                    if depth[c] < 0: depth[c] = depth[i] + 1; nxt.append(c)
            frontier = nxt
        self.depth = depth
        unmat = sum(1 for i, c in enumerate(self.ids) if set(hier.get(c, [])) - {self.ids[p] for p in self.par[i]})
        self.ont = {"ont_unmaterialised_share": unmat / max(1, n), "ont_rel_density": len(g["rel"]) / max(1, n),
                    "ont_log_classes": float(np.log(n))}

    def _asserted_ancestors(self, i):
        seen, stack = set(), list(self.par[i])
        while stack:
            j = stack.pop()
            if j not in seen: seen.add(j); stack.extend(self.par[j])
        seen.discard(i); return seen

    def _inferred_ancestors(self, c):
        seen, stack = set(), list(self.hier.get(c, []))
        while stack:
            p = stack.pop()
            if p not in seen: seen.add(p); stack.extend(self.hier.get(p, []))
        seen.discard(c); return seen

    def features(self, c):
        if c not in self.idx or c not in self.hier: return None
        i = self.idx[c]; asserted = {self.ids[p] for p in self.par[i]}; direct = set(self.hier[c])
        f = {"n_asserted": len(asserted), "n_inferred_direct": len(direct), "n_unmaterialised": len(direct - asserted),
             "n_redundant": len(asserted - direct),
             "ancestor_gap": len(self._inferred_ancestors(c)) - len(self._asserted_ancestors(i)),
             "n_children": len(self.chi[i]), "rel_out": int(self.rel_out[i]), "rel_in": int(self.rel_in[i]),
             "depth": int(self.depth[i]), "name_words": len(str(self.names[i]).split())}
        f.update(self.ont); return f


def main():
    D = pickle.loads(lzma.decompress(open(os.path.join(paths.DATA, "studyB.pkl.xz"), "rb").read()))
    H = pickle.loads(lzma.decompress(open(os.path.join(paths.DATA, "hier.pkl.xz"), "rb").read()))
    snaps = {}
    def snap(S, o):
        if (S, o) not in snaps: snaps[(S, o)] = Snapshot(D["graphs"][S][o], H[S][o])
        return snaps[(S, o)]
    # training examples: own-namespace history edits, features on r1
    hist = {}
    for C in ["2021-07-01", "2023-07-01"]:
        for o, h in D["history"][C].items():
            r1 = h["r1"]; s = snap(r1, o); rows = []
            for e in h["A"]:
                if not e["own"]: continue
                f = s.features(e["x"])
                if f is None: continue
                f["y"] = int(bool(e["entailed"])); rows.append(f)
            hist[(C, o)] = pd.DataFrame(rows, columns=FEATS + ["y"])
    # component ranks: R0 (Study A) and L0 (Study C)
    A = pd.concat([pd.read_csv(f) for f in glob.glob(f"{paths.RESULTS}/study_a/ranks/*.csv") if os.path.getsize(f) > 20], ignore_index=True)
    R0 = A[A.model == "reasoner: nearest inferred ancestor"][["cutoff", "ontology", "task", "i", "rank"]].rename(columns={"rank": "rank_R0"})
    Cr = pd.concat([pd.read_csv(f) for f in glob.glob(f"{paths.RESULTS}/study_c/ranks/h6_*.csv.gz") if len(gzip.open(f).read(10)) > 5], ignore_index=True)
    L0 = Cr[Cr.regime == "L0"][["cutoff", "foldset", "fold", "ontology", "task", "i", "kind", "h", "entailed", "rank"]].rename(columns={"rank": "rank_L0"})
    out, pred = [], []
    for C in ["2021-07-01", "2023-07-01"]:
        for k, fold in enumerate(D["folds"][C]["std"]):
            tr = [hist[(C, o)] for o in fold["train"] if (C, o) in hist and len(hist[(C, o)])]
            X = pd.concat(tr, ignore_index=True); w = np.concatenate([np.full(len(t), 1.0 / len(t)) for t in tr])
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                     random_state=0, verbose=-1)
            clf.fit(X[FEATS], X["y"], sample_weight=w * len(X) / w.sum())
            for o in fold["test"]:
                qs = D["queries"][C].get(o, {}).get("A", [])
                if not qs: continue
                s = snap(C, o); rows = []
                for i, q in enumerate(qs):
                    f = s.features(q["x"])
                    if f is None: continue
                    f.update(i=i, entailed=bool(q["entailed"])); rows.append(f)
                T = pd.DataFrame(rows)
                if T.empty: continue
                T["p"] = clf.predict_proba(T[FEATS])[:, 1]
                pred.append(T.assign(cutoff=C, fold=k, ontology=o, n_train=len(X), share_train=X.y.mean())[["cutoff", "fold", "ontology", "i", "entailed", "p", "n_train", "share_train"] + FEATS])
                m = L0[(L0.cutoff == C) & (L0.foldset == "std") & (L0.ontology == o)].merge(R0[(R0.cutoff == C) & (R0.ontology == o)], on=["cutoff", "ontology", "task", "i"]).merge(T[["i", "p"]], on="i")
                for reg, th in THRESHOLDS.items():
                    out.append(m.assign(regime=reg, rank=np.where(m.p >= th, m.rank_R0, m.rank_L0), to_reasoner=m.p >= th))
    os.makedirs(f"{paths.RESULTS}/study_g", exist_ok=True)
    pd.concat(out, ignore_index=True).to_csv(f"{paths.RESULTS}/study_g/switch_ranks.csv.gz", index=False)
    pd.concat(pred, ignore_index=True).to_csv(f"{paths.RESULTS}/study_g/predictions.csv.gz", index=False)
    n = {C: sum(len(hist[(C, o)]) for (CC, o) in hist if CC == C) for C in ["2021-07-01", "2023-07-01"]}
    print("history training examples per cutoff (all ontologies):", n)


if __name__ == "__main__":
    main()
