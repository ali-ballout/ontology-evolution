"""Figures 3 and 4 of the article: hidden links versus real edits per ontology, and language-model reranking by edit window.
Writes reports/figures/fig_hidden_vs_real.pdf, reports/figures/fig_llm_by_window.pdf and
reports/deletion_vs_real_per_ontology.csv. Run from the package root (reproduce.sh does this) after analyze_h.py."""
import glob, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RES, OUT = "results", "reports"
os.makedirs(f"{OUT}/figures", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight"})
W = 4.88


def per_ontology(d):
    """Mean reciprocal rank per ontology, keeping ontologies with at least 10 queries."""
    nq = d.groupby("ontology").i.nunique()
    return d[d.ontology.isin(nq[nq >= 10].index)].groupby("ontology").rr.mean()


# ---- Figure 3: the same GNN (regime R, three seeds) on hidden links and on real later edits
D = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/study_f/deletion_ranks/*.csv.gz")], ignore_index=True)
D["rr"] = 1 / D["rank"]
G = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/study_b/ranks/*_std_*.csv.gz") if "__ranker" not in f],
              ignore_index=True)
G = G[G.regime == "R"].copy(); G["rr"] = 1 / G["rank"]
rows = []
for C in sorted(D.cutoff.unique()):
    hid = per_ontology(D[(D.cutoff == C) & (~D.in_training) & D.model.str.startswith("GNN")]
                       .groupby(["ontology", "i"]).rr.mean().reset_index())
    g = G[(G.cutoff == C) & (~G.in_training)]
    mov = per_ontology(g[(g.task == "A") & (g.entailed == False)].groupby(["ontology", "i"]).rr.mean().reset_index())
    new = per_ontology(g[g.task == "B"].groupby(["ontology", "i"]).rr.mean().reset_index())
    for o in hid.index:
        rows.append(dict(cutoff=int(C[:4]), ontology=o, hidden=hid[o], real_moves=mov.get(o, np.nan), real_new=new.get(o, np.nan)))
P = pd.DataFrame(rows)
P.to_csv(f"{OUT}/deletion_vs_real_per_ontology.csv", index=False)
for C, g in P.groupby("cutoff"):
    a, b = g.dropna(subset=["real_moves"]), g.dropna(subset=["real_new"])
    print(C, f"moves: hidden {a.hidden.mean():.3f} real {a.real_moves.mean():.3f} ({len(a)} ontologies); "
             f"new classes: hidden {b.hidden.mean():.3f} real {b.real_new.mean():.3f} ({len(b)})")

fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
sty = {2019: ("#8c8c8c", "o"), 2021: ("#555555", "s"), 2023: ("#1a1a1a", "^")}
for ax, col, title in [(axs[0], "real_moves", "Moves not derivable"), (axs[1], "real_new", "New classes")]:
    d = P.dropna(subset=[col])
    ax.plot([0, 0.85], [0, 0.85], ls="--", lw=0.8, color="#6B6B6B", zorder=1)
    for c, (colr, m) in sty.items():
        g = d[d.cutoff == c]
        ax.scatter(g.hidden, g[col], s=16, marker=m, facecolor="none", edgecolor=colr, lw=0.9, zorder=2)
    ax.text(0.04, 0.96, f"{int((d[col] < d.hidden).sum())} of {len(d)}\nbelow the line", transform=ax.transAxes,
            ha="left", va="top", fontsize=7)
    ax.text(0.20, 0.15, "equal", fontsize=7, color="#6B6B6B", ha="center", va="top", rotation=45, rotation_mode="anchor")
    ax.set_xlim(0, 0.85); ax.set_ylim(0, 0.85); ax.set_aspect("equal")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title(title); ax.set_xlabel("MRR on hidden links")
axs[0].set_ylabel("MRR on real later edits"); axs[1].set_yticklabels([])
for ax, l, dx in [(axs[0], "a", -0.18), (axs[1], "b", -0.08)]:
    ax.text(dx, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.legend(handles=[Line2D([], [], ls="", marker=m, mfc="none", mec=colr, label=f"{c} cutoff") for c, (colr, m) in sty.items()],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), handletextpad=0.2, columnspacing=1.2)
fig.subplots_adjust(wspace=0.1)
fig.savefig(f"{OUT}/figures/fig_hidden_vs_real.pdf"); plt.close(fig)

# ---- Figure 4: reciprocal rank per edit window, from section (3) of reports/study_h.txt
rep = open(f"{OUT}/study_h.txt").read()
B = pd.DataFrame(re.findall(r"(\d{4}) ([AB]) (\S+)\s*: ranker ([\d.]+), Haiku 4.5 ([\d.]+), Opus 4.6 ([\d.]+), Haiku 5.5 ([\d.]+)", rep),
                 columns=["cutoff", "task", "bin", "ranker", "h45", "o46", "h55"])
for c in ["ranker", "h45", "o46", "h55"]: B[c] = B[c].astype(float)
B["cutoff"] = B.cutoff.astype(int); B["start"] = B.cutoff + B.bin.map({"1y": 0, "2y": 1, "3y+": 2})
wins = sorted(B.start.unique()); xs = {s: i for i, s in enumerate(wins)}
ser = [("ranker", "Learned ranker alone", "#6B6B6B", "s", "--"), ("h45", "Haiku 4.5", "#0072B2", "o", "-"),
       ("o46", "Opus 4.6", "#009E73", "^", "-"), ("h55", "Haiku 5.5", "#882255", "D", "-")]
fig, axs = plt.subplots(2, 1, figsize=(W, 4.1), sharex=True)
for ax, t, title in [(axs[0], "A", "Re-parenting existing classes"), (axs[1], "B", "Placing new classes")]:
    d = B[B.task == t]
    ax.axvspan(5.5, 6.5, color="#ececec", zorder=0, lw=0)
    for key, lab, colr, m, ls in ser:
        for c in [2019, 2021, 2023]:
            g = d[d.cutoff == c].sort_values("start")
            ax.plot([xs[s] for s in g.start], g[key], color=colr, marker=m, ms=4, lw=1.2, ls=ls, label=lab if c == 2019 else None)
    ax.set_title(title); ax.set_ylabel("Mean reciprocal rank"); ax.set_xlim(-0.4, 6.6)
    for xb in (1.5, 3.5): ax.axvline(xb, color="#bdbdbd", lw=0.6, zorder=0)
axs[0].set_ylim(0.0, 0.5); axs[1].set_ylim(0.3, 0.75)
axs[0].text(6.0, 0.02, "after the\ntraining data", ha="center", va="bottom", fontsize=7)
axs[1].set_xticks(range(len(wins))); axs[1].set_xticklabels([f"{s}–{str(s + 1)[2:]}" for s in wins])
axs[1].set_xlabel("Year in which the edit first appeared (July to July)")
for ax, l in zip(axs, "ab"):
    ax.text(-0.12, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
axs[0].legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.42), handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
fig.subplots_adjust(hspace=0.38)
fig.savefig(f"{OUT}/figures/fig_llm_by_window.pdf"); plt.close(fig)
