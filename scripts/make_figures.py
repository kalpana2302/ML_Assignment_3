import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
SHORT_CLASSES = ["air", "auto", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

FIG_DIRS = ["figures", "report/figures"]
for d in FIG_DIRS:
    os.makedirs(d, exist_ok=True)


def save_fig(fig, name):
    for d in FIG_DIRS:
        fig.savefig(os.path.join(d, f"{name}.pdf"))
        fig.savefig(os.path.join(d, f"{name}.png"), dpi=220)
    plt.close(fig)
    print(f"  Saved {name}.pdf (+ .png)")


def make_fig1_q1a(q1):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    styles = {
        "MLP_Plain": ("#7f7f7f", "--", "MLP-Plain (52.99%)"),
        "MLP_Opt":   ("#1f77b4", "-",  "MLP-Opt (53.51%)"),
        "MLP_Reg":   ("#ff7f0e", "-",  "MLP-Reg (56.00%)"),
        "MLP_Aug":   ("#2ca02c", "-",  "MLP-Aug (59.38%)"),
    }
    epochs = np.arange(1, 51)

    for k, (col, ls, label) in styles.items():
        h = q1["q1a"][k]["history"]
        axes[0].plot(epochs, np.array(h["train_acc"]) * 100, color=col, ls=":", lw=1.1, alpha=0.65)
        axes[0].plot(epochs, np.array(h["val_acc"]) * 100, color=col, ls=ls, lw=1.8, label=label)

        axes[1].plot(epochs, h["train_loss"], color=col, ls=":", lw=1.1, alpha=0.65)
        axes[1].plot(epochs, h["val_loss"], color=col, ls=ls, lw=1.8, label=label)

    axes[0].set_title("(a) Accuracy (solid: val, dotted: train)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(30, 103)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    axes[1].set_title("(b) Cross-Entropy Loss (solid: val, dotted: train)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_ylim(0, 5.0)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig1_q1a_curves")


def make_fig2_q1b(q1):
    q1b = q1["q1b"]
    t = q1b["trajectory"]
    ep = np.array(t["epoch"])

    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    ax.axvspan(1, q1b["best_val_epoch"], color="#e8f5e9", alpha=0.6, label="Phase 1: Structure learning")
    ax.axvspan(q1b["best_val_epoch"], ep[-1], color="#ffebee", alpha=0.45, label="Phase 2: Memorisation")

    ax.plot(ep, np.array(t["train_clean_acc"]) * 100, color="#1f77b4", lw=1.8, label="Train clean subset (true label)")
    ax.plot(ep, np.array(t["val_clean_acc"]) * 100, color="#2ca02c", lw=2.0, label="Validation clean (generalisation)")
    ax.plot(ep, np.array(t["train_noisy_true_acc"]) * 100, color="#ff7f0e", lw=2.0, ls="--", label="Train noisy subset (hidden TRUE label)")
    ax.plot(ep, np.array(t["train_noisy_given_acc"]) * 100, color="#d62728", lw=2.0, label="Train noisy subset (corrupted label = mem.)")

    ep_true = q1b["peak_noisy_true_epoch"]
    val_true = q1b["peak_noisy_true_acc"] * 100
    ep_val = q1b["best_val_epoch"]
    val_pk = q1b["best_val_acc"] * 100

    ax.axvline(ep_val, color="#2e7d32", ls=":", lw=1.3)
    ax.scatter([ep_true], [val_true], color="#ff7f0e", s=32, zorder=5)
    ax.scatter([ep_val], [val_pk], color="#2ca02c", s=32, zorder=5)
    ax.annotate(f"Peak noisy-TRUE\n{val_true:.1f}% (ep {ep_true})", xy=(ep_true, val_true),
                xytext=(ep_true + 6, val_true + 8), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#cc6600"))
    ax.annotate(f"Peak val {val_pk:.1f}% (ep {ep_val})\nTest={q1b['early_stop_test_acc']*100:.2f}%",
                xy=(ep_val, val_pk), xytext=(ep_val + 7, val_pk + 18), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#2e7d32"))
    ax.annotate(f"Ep 60 Test={q1b['final_test_acc']*100:.2f}%", xy=(60, t["val_clean_acc"][-1]*100),
                xytext=(44, 21), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#2ca02c"))

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(1, 60)
    ax.set_ylim(0, 104)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", fontsize=7.2, frameon=True, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, "fig2_q1b_memorization")


def make_fig3_q2(q2):
    m = q2["models"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9))

    # Panel (a): Test accuracy MLP vs CNN across 3 conditions
    conds = ["Clean", "Patch 8x8", "Pixel 1x1"]
    mlp_accs = [m["MLP_Clean"]["test_metrics"]["acc"]*100,
                m["MLP_Patch8"]["test_metrics"]["acc"]*100,
                m["MLP_Perm1x1"]["test_metrics"]["acc"]*100]
    cnn_accs = [m["CNN_Clean"]["test_metrics"]["acc"]*100,
                m["CNN_Patch8"]["test_metrics"]["acc"]*100,
                m["CNN_Perm1x1"]["test_metrics"]["acc"]*100]
    x = np.arange(len(conds))
    w = 0.35
    b1 = axes[0].bar(x - w/2, mlp_accs, w, label="MLP (698K)", color="#5b8db8")
    b2 = axes[0].bar(x + w/2, cnn_accs, w, label="CNN (694K)", color="#d95f02")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=7.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds)
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("(a) Spatial Disruption Test Acc.")
    axes[0].legend(loc="upper right", fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel (b): Reliability diagram (calibration)
    rel_specs = [
        ("CNN_Clean",   "#2ca02c", "o-", f"CNN-Clean (ECE={m['CNN_Clean']['test_metrics']['ece']:.3f})"),
        ("CNN_Patch8",  "#ff7f0e", "s-", f"CNN-Patch8 (ECE={m['CNN_Patch8']['test_metrics']['ece']:.3f})"),
        ("CNN_Perm1x1", "#d62728", "^-", f"CNN-Perm1x1 (ECE={m['CNN_Perm1x1']['test_metrics']['ece']:.3f})"),
        ("MLP_Clean",   "#1f77b4", "d--", f"MLP-Clean (ECE={m['MLP_Clean']['test_metrics']['ece']:.3f})"),
    ]
    axes[1].plot([0, 1], [0, 1], "k:", lw=1.0, label="Perfect calib.")
    for key, col, fmt, lbl in rel_specs:
        bins = m[key]["test_metrics"]["ece_bins"]
        xs = [b["avg_conf"] for b in bins if b["count"] >= 20]
        ys = [b["avg_acc"] for b in bins if b["count"] >= 20]
        axes[1].plot(xs, ys, fmt, color=col, lw=1.4, ms=3.5, label=lbl)
    axes[1].set_xlabel("Mean Predicted Confidence")
    axes[1].set_ylabel("Empirical Accuracy")
    axes[1].set_xlim(0.15, 1.02)
    axes[1].set_ylim(0.15, 1.02)
    axes[1].set_title("(b) Test Reliability Diagram")
    axes[1].legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.9)
    axes[1].grid(alpha=0.25)

    # Panel (c): Per-class CNN accuracy drop (Clean -> Patch8 -> Perm1x1)
    cx = np.arange(10)
    clean_c = [m["CNN_Clean"]["test_metrics"]["per_class_acc"][c]*100 for c in CIFAR10_CLASSES]
    patch_c = [m["CNN_Patch8"]["test_metrics"]["per_class_acc"][c]*100 for c in CIFAR10_CLASSES]
    perm_c  = [m["CNN_Perm1x1"]["test_metrics"]["per_class_acc"][c]*100 for c in CIFAR10_CLASSES]
    axes[2].plot(cx, clean_c, "o-", color="#2ca02c", lw=1.6, ms=4, label="Clean")
    axes[2].plot(cx, patch_c, "s-", color="#ff7f0e", lw=1.6, ms=4, label="Patch 8x8")
    axes[2].plot(cx, perm_c,  "^-", color="#d62728", lw=1.6, ms=4, label="Pixel 1x1")
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(SHORT_CLASSES, rotation=38, ha="right")
    axes[2].set_ylabel("CNN Test Accuracy (%)")
    axes[2].set_ylim(28, 100)
    axes[2].set_title("(c) CNN Per-Class Sensitivity")
    axes[2].legend(loc="lower right", fontsize=7.2)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig3_q2_analysis")


def make_fig4_q3_visuals():
    d = np.load("logs/q3_visual_samples.npz")
    n_cols = 8
    rows = [
        ("Clean\n(GT)", d["clean"], d["pred_clean"]),
        ("AE d=32\n(clean)", d["recon_d32"], None),
        ("AE d=128\n(clean)", d["recon_d128"], None),
        ("AE d=512\n(clean)", d["recon_d512"], None),
        ("Noisy\n(σ=0.20)", d["noisy"], d["pred_noisy"]),
        ("Clean-AE\nDenoised", d["denoise_clean_ae"], d["pred_clean_ae"]),
        ("DAE d=512\nDenoised", d["denoise_dae"], d["pred_dae"]),
    ]
    labels = d["labels"]

    fig, axes = plt.subplots(len(rows), n_cols, figsize=(7.4, 5.4))
    for r, (row_lbl, imgs, preds) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            img = np.clip(imgs[c].transpose(1, 2, 0), 0.0, 1.0)
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(CIFAR10_CLASSES[labels[c]], fontsize=8, pad=2)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=7.5, rotation=0, labelpad=34, va="center", ha="right")
            if preds is not None:
                ok = (preds[c] == labels[c])
                col = "#1b7837" if ok else "#b2182b"
                ax.set_xlabel(SHORT_CLASSES[preds[c]], fontsize=7, color=col, labelpad=1.5)
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(col)
                    sp.set_linewidth(1.1)
            else:
                for sp in ax.spines.values():
                    sp.set_visible(False)

    fig.subplots_adjust(wspace=0.08, hspace=0.35)
    save_fig(fig, "fig4_q3_visuals")


def make_fig5_q3_tradeoff(q3):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))

    # Panel (a): Q3(b) Fixed CNN accuracy across input conditions
    ev = q3["q3b"]["fixed_cnn_eval"]
    names = ["Clean\nRef.", "Clean->\nAE512", "Noisy\n(σ=0.2)", "Noisy->\nAE512", "Noisy->\nDAE512"]
    vals = [
        ev["clean_reference"]["acc"] * 100,
        ev["clean_via_clean_ae"]["acc"] * 100,
        ev["corrupted_images"]["acc"] * 100,
        ev["clean_ae_reconstructions"]["acc"] * 100,
        ev["dae_reconstructions"]["acc"] * 100,
    ]
    colors = ["#2ca02c", "#66c2a5", "#d62728", "#ff7f0e", "#1f77b4"]
    bars = axes[0].bar(range(len(names)), vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, fontsize=7.5)
    axes[0].set_ylabel("Fixed CNN Test Acc. (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("(a) Q3(b): Fixed CNN on Denoised Inputs")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel (b): Q3(c) Reconstruction PSNR vs Frozen Linear Probe Test Acc
    q3c = q3["q3c"]
    order = ["AE_d32", "AE_d128", "AE_d512", "DAE_d512"]
    psnrs = [q3c[k]["test_clean_psnr"] for k in order]
    probes = [q3c[k]["probe_test_acc"] * 100 for k in order]

    # Connect Clean AEs with a curve; show DAE separately to spotlight disagreement
    axes[1].plot(psnrs[:3], probes[:3], "o-", color="#1f77b4", lw=1.8, ms=6, label="Clean AEs")
    axes[1].scatter([psnrs[3]], [probes[3]], color="#d62728", marker="D", s=55, zorder=5, label="DAE (d=512)")

    offsets = {
        "AE_d32":   (0.25, -2.0),
        "AE_d128":  (0.25, -2.0),
        "AE_d512":  (-2.6, -2.5),
        "DAE_d512": (-3.0,  1.2),
    }
    for k, px, py in zip(order, psnrs, probes):
        dx, dy = offsets[k]
        axes[1].annotate(f"{k}\n({py:.1f}%, {px:.1f}dB)", xy=(px, py),
                         xytext=(px + dx, py + dy), fontsize=7.2,
                         color="#b2182b" if "DAE" in k else "#1f4e79")

    # Dashed arrow highlighting DAE vs AE_d512 disagreement
    axes[1].annotate("", xy=(psnrs[3], probes[3]), xytext=(psnrs[2], probes[2]),
                     arrowprops=dict(arrowstyle="->", ls="--", lw=1.2, color="#d62728"))
    axes[1].set_xlabel("Clean Test Reconstruction Quality (PSNR, dB)")
    axes[1].set_ylabel("Frozen Linear Probe Test Acc. (%)")
    axes[1].set_xlim(18.0, 29.5)
    axes[1].set_ylim(29.0, 56.0)
    axes[1].set_title("(b) Q3(c): Reconstruction vs. Class Info")
    axes[1].legend(loc="lower right", fontsize=7.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig5_q3_tradeoff")


def make_fig6_q4a(q4):
    sweep = q4["q4a"]["sweep"]
    sel = q4["q4a"]["selected"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    k_styles = {
        "linear": ("#1f77b4", "o-", "Linear"),
        "poly":   ("#ff7f0e", "s-", "Poly (deg=3)"),
        "rbf":    ("#2ca02c", "^-", "RBF"),
    }

    for k_name, (col, fmt, lbl) in k_styles.items():
        rows = sorted([r for r in sweep if r["kernel"] == k_name], key=lambda x: x["C"])
        cs = [r["C"] for r in rows]
        tr = [r["train_acc"] * 100 for r in rows]
        va = [r["val_acc"] * 100 for r in rows]
        sv = [r["sv_fraction"] * 100 for r in rows]

        axes[0].plot(cs, va, fmt, color=col, lw=1.8, ms=4.5, label=f"{lbl} (val)")
        axes[0].plot(cs, tr, ":", color=col, lw=1.1, alpha=0.55)
        axes[1].plot(cs, sv, fmt, color=col, lw=1.8, ms=4.5, label=lbl)

    # Mark selected model
    axes[0].scatter([sel["C"]], [sel["val_acc"] * 100], s=90, facecolors="none",
                    edgecolors="black", linewidths=1.5, zorder=6,
                    label=f"Selected: {sel['kernel']}, C={sel['C']}")
    axes[1].scatter([sel["C"]], [sel["sv_fraction"] * 100], s=90, facecolors="none",
                    edgecolors="black", linewidths=1.5, zorder=6)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Regularization Parameter C (log scale)")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("(a) Validation (solid) & Train (dotted) Acc.")
    axes[0].legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.9)

    axes[1].set_ylabel("Support Vector Fraction (%)")
    axes[1].set_title("(b) Fraction of Training Points as SVs")
    axes[1].legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig6_q4a_svm_sweep")


def make_fig7_q4b(q4):
    d = np.load("logs/q4_visual_samples.npz")
    pairs = q4["q4b"]["hard_pairs"]

    fig, axes = plt.subplots(3, 8, figsize=(8.2, 4.2))
    for r, p in enumerate(pairs):
        idx = p["rank"] - 1
        prefix = f"pair{idx}_{p['class_1']}_{p['class_2']}"
        sv_imgs = d[f"{prefix}_sv_imgs"]   # (4, 3, 32, 32)
        te_imgs = d[f"{prefix}_te_imgs"]   # (4, 3, 32, 32)
        sv_meta = p["selected_svs"]
        te_meta = p["nearest_test_examples"][:4]

        for c in range(4):
            ax = axes[r, c]
            ax.imshow(np.clip(sv_imgs[c].transpose(1, 2, 0), 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            sm = sv_meta[c]
            ax.set_xlabel(f"{SHORT_CLASSES[CIFAR10_CLASSES.index(sm['true_class'])]}\nf={sm['ovo_score']:+.2f}",
                          fontsize=6.6, labelpad=1.5)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#1f77b4")
                sp.set_linewidth(1.0)
            if r == 0:
                ax.set_title(f"Train SV {c+1}", fontsize=7.5, pad=2)
            if c == 0:
                ax.set_ylabel(f"{p['class_1']}\nvs\n{p['class_2']}\n({p['test_symmetric_errors']} errs)",
                              fontsize=7.3, rotation=0, labelpad=30, va="center", ha="right")

        for c in range(4):
            ax = axes[r, 4 + c]
            ax.imshow(np.clip(te_imgs[c].transpose(1, 2, 0), 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            tm = te_meta[c]
            ok = tm["is_correct"]
            col = "#1b7837" if ok else "#b2182b"
            t_s = SHORT_CLASSES[CIFAR10_CLASSES.index(tm["true_class"])]
            p_s = SHORT_CLASSES[CIFAR10_CLASSES.index(tm["pred_class"])]
            ax.set_xlabel(f"T:{t_s} P:{p_s}\nf={tm['ovo_score']:+.2f}", fontsize=6.4, color=col, labelpad=1.5)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(col)
                sp.set_linewidth(1.2)
            if r == 0:
                ax.set_title(f"Test Near {c+1}", fontsize=7.5, pad=2)

    fig.subplots_adjust(wspace=0.14, hspace=0.52)
    save_fig(fig, "fig7_q4b_boundary")


def make_fig8_q4c(q4):
    q4c = q4["q4c"]
    cont = np.array(q4c["contingency_table_ordered"])
    K = cont.shape[0]
    pcc = q4c["per_class_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Test cluster-to-class contingency heatmap
    im = axes[0].imshow(cont, cmap="Blues", aspect="auto")
    axes[0].set_xticks(range(10))
    axes[0].set_xticklabels(SHORT_CLASSES, rotation=35, ha="right")
    axes[0].set_yticks(range(K))
    axes[0].set_yticklabels([f"C{i}" for i in range(K)])
    axes[0].set_xlabel("True CIFAR-10 Test Class")
    axes[0].set_ylabel("Unsupervised Cluster")
    axes[0].set_title(f"(a) Test Contingency ({q4c['selected']['method']}, K={K} | ARI={q4c['test_ari']:.3f}, NMI={q4c['test_nmi']:.3f})")

    vmax = cont.max()
    for i in range(K):
        for j in range(10):
            val = cont[i, j]
            if val > 0:
                axes[0].text(j, i, str(val), ha="center", va="center",
                             fontsize=6.5, color="white" if val > 0.52 * vmax else "black")

    # Panel (b): Per-class SVM Recall vs Clustering Concentration & Purity
    y_pos = np.arange(10)
    svm_rec = [d["svm_test_recall"] * 100 for d in pcc]
    cl_conc = [d["class_concentration_in_dom_cluster"] * 100 for d in pcc]
    cl_pur  = [d["dom_cluster_purity_for_class"] * 100 for d in pcc]

    h = 0.27
    axes[1].barh(y_pos - h, svm_rec, height=h, color="#2ca02c", label="SVM Test Recall")
    axes[1].barh(y_pos,     cl_conc, height=h, color="#1f77b4", label="Cluster Concentration")
    axes[1].barh(y_pos + h, cl_pur,  height=h, color="#ff7f0e", label="Dom. Cluster Purity")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(SHORT_CLASSES)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Percentage (%)")
    axes[1].set_xlim(0, 105)
    axes[1].set_title("(b) SVM vs. Clustering by Class")
    axes[1].legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig8_q4c_clustering")


def main():
    print("Loading logs...")
    with open("logs/q1_results.json") as f: q1 = json.load(f)
    with open("logs/q2_results.json") as f: q2 = json.load(f)
    with open("logs/q3_results.json") as f: q3 = json.load(f)
    with open("logs/q4_results.json") as f: q4 = json.load(f)

    print("Generating CVPR figures...")
    make_fig1_q1a(q1)
    make_fig2_q1b(q1)
    make_fig3_q2(q2)
    make_fig4_q3_visuals()
    make_fig5_q3_tradeoff(q3)
    make_fig6_q4a(q4)
    make_fig7_q4b(q4)
    make_fig8_q4c(q4)
    print("All 8 figures generated successfully in figures/ and report/figures/.")


if __name__ == "__main__":
    main()
