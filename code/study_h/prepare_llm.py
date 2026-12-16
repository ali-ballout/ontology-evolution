"""Study H (protocols/study_h.md): prompts for reranking the tuned ranker's top 20 with a language model.
Selects the queries of the horizon bins used by the study (2019 and 2021: 1y and 2y; 2023: 1y, 2y and 3y+), at most CAP per
cutoff, ontology, task and bin (fixed seed; every query in the 2023 1y and 3y+ bins, which carry the memorisation test), from the Study D lists of the tuned ranker (GBR_del_c, std folds).
For each query writes the prompt and, separately, which of the 20 listed classes are correct (Study D's definition: a
parent of the query in the November 2026 release that existed at the cutoff and was not its parent then).
Needs the November 2026 releases (code/prepare/fetch_snapshots.py; directory CURRENT_DIR or snapshots/current).
Writes results/study_h/queries.csv.gz (with the correct positions) and results/study_h/prompts.jsonl.
usage: prepare_llm.py"""
import os, sys, glob, json, lzma, pickle, collections
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import paths, obo

CAP = 30; SEED = 7; UNCAPPED = {("2023-07-01", "1y"), ("2023-07-01", "3y+")}   # bins of the memorisation test: every query
BINS = {"2019-07-01": ["1y", "2y"], "2021-07-01": ["1y", "2y"], "2023-07-01": ["1y", "2y", "3y+"]}
TITLE = {"aism": "Ontology for the Anatomy of the Insect SkeletoMuscular system", "chmo": "Chemical Methods Ontology",
         "cl": "Cell Ontology", "cmo": "Clinical Measurement Ontology", "colao": "Coleoptera Anatomy Ontology",
         "eco": "Evidence and Conclusion Ontology", "ehdaa2": "Human Developmental Anatomy Ontology",
         "envo": "Environment Ontology", "fbcv": "FlyBase Controlled Vocabulary", "go": "Gene Ontology",
         "hao": "Hymenoptera Anatomy Ontology", "lepao": "Lepidoptera Anatomy Ontology", "maxo": "Medical Action Ontology",
         "mi": "Molecular Interactions Controlled Vocabulary", "miro": "Mosquito Insecticide Resistance Ontology",
         "mmo": "Measurement Method Ontology", "mod": "Protein Modification Ontology", "mop": "Molecular Process Ontology",
         "mpath": "Mouse Pathology Ontology", "ms": "Mass Spectrometry Ontology", "nbo": "Neuro Behavior Ontology",
         "obi": "Ontology for Biomedical Investigations", "omp": "Ontology of Microbial Phenotypes",
         "pato": "Phenotype And Trait Ontology", "peco": "Plant Experimental Conditions Ontology",
         "plana": "Planarian Anatomy Ontology", "po": "Plant Ontology", "poro": "Porifera Ontology",
         "pw": "Pathway Ontology", "rs": "Rat Strain Ontology", "rxno": "Name Reaction Ontology",
         "so": "Sequence Ontology", "symp": "Symptom Ontology", "to": "Plant Trait Ontology",
         "uberon": "Uberon Multi-Species Anatomy Ontology", "wbbt": "C. elegans Gross Anatomy Ontology",
         "wbphenotype": "C. elegans Phenotype Ontology", "xao": "Xenopus Anatomy Ontology",
         "xco": "Experimental Condition Ontology", "xlmod": "Cross-Linker and Derivatization Reagents Ontology",
         "zfa": "Zebrafish Anatomy Ontology"}
SYSTEM = "You are an experienced ontology curator. You answer with numbers only."


def prompt(ont, task, label, current, cands):
    lines = [f"Ontology: {TITLE.get(ont, ont.upper())}", f'Class: "{label}"']
    if task == "A":
        lines.append("Current parents: " + ("; ".join(f'"{p}"' for p in current) if current else "none"))
        lines.append("The curators are giving this class a new parent (superclass). Which of the candidates below is the "
                     "most likely correct new parent?")
    else:
        lines.append("This class is being added to the ontology. Which of the candidates below is the most likely "
                     "correct parent (superclass)?")
    lines.append("Candidates:")
    lines += [f"{k + 1}. {c}" for k, c in enumerate(cands)]
    lines.append("Answer with the numbers of the 10 most likely parents, best first, separated by commas. "
                 "Output only the numbers.")
    return "\n".join(lines)


def main():
    cur_dir = os.environ.get("CURRENT_DIR", os.path.join(paths.SNAPSHOTS, "current"))
    D = pickle.loads(lzma.decompress(open(os.path.join(paths.DATA, "studyB.pkl.xz"), "rb").read()))
    LD = os.path.join(paths.RESULTS, "study_d", "lists")
    L = pd.concat([pd.read_csv(f) for f in glob.glob(f"{LD}/*_std_*.csv.gz")], ignore_index=True)
    L = L[L.model == "GBR_del_c"].set_index(["cutoff", "ontology", "task", "i"]).top20
    rows, prompts = [], []
    rng = np.random.default_rng(SEED)
    pcur_cache = {}; listed = {(c, n) for c, n, _, _ in L.index}
    for C, bins in BINS.items():
        for o in sorted(D["queries"][C]):
            if (C, o) not in listed: continue
            g = D["graphs"][C][o]; ids = g["ids"]; names = {c: (nm or c) for c, nm in zip(ids, g["names"])}; cC = set(ids)
            pC = collections.defaultdict(set)
            for a, b in np.asarray(g["isa"]).reshape(-1, 2): pC[ids[a]].add(ids[b])
            if o not in pcur_cache:
                r = obo.load(os.path.join(cur_dir, f"{o}.obo")); pc = collections.defaultdict(set)
                for a, b in r["isa"]: pc[r["ids"][a]].add(r["ids"][b])
                pcur_cache[o] = pc
            pcur = pcur_cache[o]
            for task in "AB":
                qs = D["queries"][C][o][task]
                for b in bins:
                    idx = [i for i, q in enumerate(qs) if q["h"] == b and (C, o, task, i) in L.index]
                    if len(idx) > CAP and (C, b) not in UNCAPPED: idx = sorted(rng.choice(idx, CAP, replace=False).tolist())
                    for i in idx:
                        q = qs[i]; x = q["x"]; cands = L[(C, o, task, i)].split("|")
                        corr = (pcur.get(x, set()) & cC) - pC.get(x, set())
                        labs = [names.get(c, c) for c in cands]
                        dup = {l for l in labs if labs.count(l) > 1}
                        labs = [f"{l} ({c})" if l in dup else l for l, c in zip(labs, cands)]
                        label = names.get(x, x) if task == "A" else q["name"]
                        current = [names.get(p, p) for p in sorted(pC.get(x, set()))] if task == "A" else []
                        qid = f"{C}|{o}|{task}|{i}"
                        prompts.append({"id": qid, "system": SYSTEM, "prompt": prompt(o, task, label, current, labs)})
                        rows.append(dict(qid=qid, cutoff=C, ontology=o, task=task, i=i, h=b, kind=q.get("kind", "new"),
                                         entailed=q.get("entailed"), n_cand=len(cands),
                                         correct_pos="|".join(str(k + 1) for k, c in enumerate(cands) if c in corr),
                                         n_correct=len(corr)))
    out = os.path.join(paths.RESULTS, "study_h"); os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "queries.csv.gz"), index=False)
    with open(os.path.join(out, "prompts.jsonl"), "w", encoding="utf8") as f:
        for p in prompts: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(pd.DataFrame(rows).groupby(["cutoff", "task", "h"]).size().to_string())
    print("total", len(rows))


if __name__ == "__main__":
    main()
