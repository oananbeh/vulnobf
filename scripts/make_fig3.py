"""Regenerate Fig. 3 (AUC by length tercile) from the failure-analysis JSONs."""
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
res, out = sys.argv[1], sys.argv[2]
D = {s: json.load(open(f"{res}/failure/failure_{s}.json"))["detectors"] for s in ("chrono", "random")}
panels = [("codebert_v2","CodeBERT"),("unixcoder_v2","UniXcoder"),("qwen","Qwen2.5-Coder"),
          ("bow","Bag-of-tokens"),("flawfinder","flawfinder"),("cppcheck","cppcheck")]
C = {"chrono": "#2b78b5", "random": "#c8652a"}
fig, axs = plt.subplots(2, 3, figsize=(13.75, 8.25), dpi=200, sharey=True)
fig.suptitle("AUC by function length tercile", x=0.05, ha="left", fontsize=22, fontweight="bold", color="#1c2a44")
fig.text(0.05, 0.915, "Clean test code, T0 regime", fontsize=13, color="#64748b")
for ax, (k, name) in zip(axs.flat, panels):
    v = {s: D[s][k]["auc_by_length_tercile"] for s in D}
    ax.axhline(0.5, color="#555", ls=":", lw=1)
    for s, ls in (("chrono", "-"), ("random", "--")):
        ax.plot(range(3), v[s], ls, color=C[s], lw=2.5, marker="o", ms=6,
                label="Chronological" if s == "chrono" else "Random pair split")
    for i in range(3):  # higher value labelled above, lower below: no collisions
        hi, lo = sorted(("chrono", "random"), key=lambda s: -v[s][i])
        ax.annotate(f"{v[hi][i]:.3f}", (i, v[hi][i]), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, fontweight="bold", color=C[hi])
        ax.annotate(f"{v[lo][i]:.3f}", (i, v[lo][i]), xytext=(0, -15), textcoords="offset points",
                    ha="center", fontsize=9, fontweight="bold", color=C[lo])
    ax.set_title(name, loc="left", fontsize=15, fontweight="bold", color="#1c2a44")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Short", "Middle", "Long"])
    ax.set_xlim(-0.3, 2.3); ax.set_ylim(0.47, 0.63)
    ax.set_yticks([0.48, 0.50, 0.54, 0.58, 0.62])
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", lw=0.8)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.05, 0.885), ncol=2, frameon=False, fontsize=12)
fig.text(0.05, 0.015, "Length is measured in lexer tokens. Shared AUC scale: 0.47-0.63. Lines are descriptive; uncertainty intervals are unavailable.",
         fontsize=10, color="#64748b")
fig.subplots_adjust(top=0.78, bottom=0.09, left=0.05, right=0.98, hspace=0.38, wspace=0.1)
fig.savefig(out)
