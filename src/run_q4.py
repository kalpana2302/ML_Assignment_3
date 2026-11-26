import json
import os
import time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    confusion_matrix, silhouette_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score
)

from utils import SEED, CIFAR10_CLASSES, set_seed, load_cifar10_tensors
from models import ConvAutoencoder


@torch.no_grad()
def extract_dae_features(dae, x_01, batch_size=512, device="cuda"):
    """Extract fixed 512-dim unsupervised latent features from Q3(b) DAE_d512 on [0,1] images."""
    dae.eval()
    feats = []
    for i in range(0, len(x_01), batch_size):
        xb = x_01[i:i + batch_size].to(device)
        feats.append(dae.encode(xb).cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float64)


def get_ovo_pair_index(c1, c2, n_classes=10):
    pairs = [(i, j) for i in range(n_classes) for j in range(i + 1, n_classes)]
    return pairs.index((c1, c2))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    train_x, train_y, val_x, val_y, test_x, test_y, splits, meta = load_cifar10_tensors("data")

    # Create & persist fixed stratified 5,000 Q4 train subset (500/class) BEFORE model selection
    q4_split_path = "data/q4_split_5k.json"
    if os.path.exists(q4_split_path):
        with open(q4_split_path, "r") as f:
            q4_split = json.load(f)
        q4_rel_pos = q4_split["train_rel_positions"]
    else:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=5000, random_state=SEED)
        q4_rel_pos, _ = next(sss.split(np.zeros(len(train_y)), train_y.numpy()))
        q4_rel_pos = q4_rel_pos.tolist()
        q4_orig_idx = [splits["train_indices"][i] for i in q4_rel_pos]
        q4_split = {
            "seed": SEED,
            "n_samples": len(q4_rel_pos),
            "class_counts": np.bincount(train_y.numpy()[q4_rel_pos]).tolist(),
            "train_rel_positions": q4_rel_pos,
            "cifar10_orig_indices": q4_orig_idx,
        }
        with open(q4_split_path, "w") as f:
            json.dump(q4_split, f)

    q4_x = train_x[q4_rel_pos]
    q4_y = train_y[q4_rel_pos]
    n_q4 = len(q4_x)
    n_per_class = n_q4 // 10
    assert n_q4 == 5000 and all(c == 500 for c in np.bincount(q4_y.numpy()))

    # Extract frozen unsupervised 512-dim features from Q3(b) DAE_d512
    print("[Q4] Extracting fixed 512-dim unsupervised features from Q3(b) DAE_d512...")
    dae = ConvAutoencoder(bottleneck_ch=32).to(device)
    dae.load_state_dict(torch.load("checkpoints/q3_DAE_d512.pt", map_location=device))

    Z_tr_raw = extract_dae_features(dae, q4_x, device=device)
    Z_va_raw = extract_dae_features(dae, val_x, device=device)
    Z_te_raw = extract_dae_features(dae, test_x, device=device)

    y_tr = q4_y.numpy()
    y_va = val_y.numpy()
    y_te = test_y.numpy()

    # Standardize strictly using the Q4 5k training subset (kept identical for Q4a, Q4b, Q4c)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(Z_tr_raw)
    X_va = scaler.transform(Z_va_raw)
    X_te = scaler.transform(Z_te_raw)
    print(f"     Features ready | Q4-Train: {X_tr.shape} | Val: {X_va.shape} | Test: {X_te.shape}")

    # ==========================================================
    # Q4(a): SVM C & Kernel Sweep (5 C values spanning 4 orders of magnitude x 3 kernels)
    # ==========================================================
    C_values = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    kernels = [
        ("linear", {"kernel": "linear"}),
        ("poly",   {"kernel": "poly", "degree": 3, "gamma": "scale", "coef0": 1.0}),
        ("rbf",    {"kernel": "rbf",  "gamma": "scale"}),
    ]

    print("\n[Q4(a)] Running SVM sweep (5 C values spanning 4 orders of magnitude x 3 kernels)...")
    sweep_results = []
    best_val_acc = -1.0
    best_entry = None
    best_svm = None

    for k_name, k_kwargs in kernels:
        for C in C_values:
            t0 = time.time()
            svm = SVC(
                C=C,
                tol=5e-3,
                decision_function_shape="ovo",
                cache_size=1000,
                random_state=SEED,
                **k_kwargs
            )
            svm.fit(X_tr, y_tr)
            tr_acc = float((svm.predict(X_tr) == y_tr).mean())
            va_acc = float((svm.predict(X_va) == y_va).mean())
            n_sv = int(len(svm.support_))
            sv_frac = float(n_sv / len(X_tr))
            elapsed = time.time() - t0

            entry = {
                "kernel": k_name,
                "C": C,
                "train_acc": tr_acc,
                "val_acc": va_acc,
                "n_sv": n_sv,
                "sv_fraction": sv_frac,
                "elapsed_sec": elapsed,
            }
            sweep_results.append(entry)
            print(f"  kernel={k_name:<6} C={C:<6g} | tr={tr_acc*100:6.2f}% | "
                  f"val={va_acc*100:6.2f}% | SV={sv_frac*100:5.2f}% ({n_sv:4d}) | {elapsed:5.1f}s")

            if (va_acc > best_val_acc) or (va_acc == best_val_acc and best_entry is not None and sv_frac < best_entry["sv_fraction"]):
                best_val_acc = va_acc
                best_entry = entry
                best_svm = svm

    print(f"\n[Q4(a)] Selected SVM (val-only): kernel={best_entry['kernel']}, C={best_entry['C']} "
          f"(Val Acc={best_entry['val_acc']*100:.2f}%, SV frac={best_entry['sv_fraction']*100:.2f}%)")

    # Evaluate selected SVM ONCE on official test set
    te_preds_svm = best_svm.predict(X_te)
    svm_test_acc = float((te_preds_svm == y_te).mean())
    svm_cm = confusion_matrix(y_te, te_preds_svm, labels=list(range(10)))
    svm_per_class_recall = {
        CIFAR10_CLASSES[c]: float(svm_cm[c, c] / svm_cm[c].sum()) for c in range(10)
    }
    print(f"        --> Selected SVM Official Test Acc: {svm_test_acc*100:.2f}%")

    # ==========================================================
    # Q4(b): 3 Difficult Class Pairs — Support Vectors & Near-Boundary Test Images
    # ==========================================================
    print("\n[Q4(b)] Analyzing 3 most difficult test class pairs (active SVs & boundary test points)...")
    pair_errors = []
    for i in range(10):
        for j in range(i + 1, 10):
            sym_err = int(svm_cm[i, j] + svm_cm[j, i])
            pair_errors.append((sym_err, i, j, int(svm_cm[i, j]), int(svm_cm[j, i])))
    pair_errors.sort(reverse=True)
    hard_pairs = pair_errors[:3]

    ovo_tr_scores = best_svm.decision_function(X_tr)  # (5000, 45)
    ovo_te_scores = best_svm.decision_function(X_te)  # (10000, 45)
    tr_preds_svm = best_svm.predict(X_tr)

    sv_indices = best_svm.support_
    sv_classes = y_tr[sv_indices]
    dual_coef = best_svm.dual_coef_

    q4b_pairs = []
    npz_payload = {}
    n_pair_train = float(2 * n_per_class)

    for rank, (sym_err, c1, c2, err_12, err_21) in enumerate(hard_pairs):
        col = get_ovo_pair_index(c1, c2)
        s_tr = ovo_tr_scores[:, col]
        s_te = ovo_te_scores[:, col]

        if float(s_tr[y_tr == c1].mean()) < float(s_tr[y_tr == c2].mean()):
            s_tr = -s_tr
            s_te = -s_te

        sv_c1_list, sv_c2_list = [], []
        for k, orig_tr_idx in enumerate(sv_indices):
            if sv_classes[k] == c1:
                alpha = float(dual_coef[c2 - 1, k])
                if abs(alpha) > 1e-7:
                    sv_c1_list.append((abs(float(s_tr[orig_tr_idx])), int(orig_tr_idx), float(s_tr[orig_tr_idx]), alpha))
            elif sv_classes[k] == c2:
                alpha = float(dual_coef[c1, k])
                if abs(alpha) > 1e-7:
                    sv_c2_list.append((abs(float(s_tr[orig_tr_idx])), int(orig_tr_idx), float(s_tr[orig_tr_idx]), alpha))

        sv_c1_list.sort(key=lambda t: t[0])
        sv_c2_list.sort(key=lambda t: t[0])

        te_mask_pair = (y_te == c1) | (y_te == c2)
        te_idx_pair = np.where(te_mask_pair)[0]
        te_scores_pair = s_te[te_idx_pair]
        te_abs_pair = np.abs(te_scores_pair)
        te_is_pair_err = ((y_te[te_idx_pair] == c1) & (te_preds_svm[te_idx_pair] == c2)) | \
                         ((y_te[te_idx_pair] == c2) & (te_preds_svm[te_idx_pair] == c1))
        te_is_correct = (te_preds_svm[te_idx_pair] == y_te[te_idx_pair])

        ovo_binary_pred = np.where(te_scores_pair >= 0, c1, c2)
        ovo_binary_err = int((ovo_binary_pred != y_te[te_idx_pair]).sum())

        sel_sv_c1 = sv_c1_list[:3]
        sel_sv_c2 = sv_c2_list[:3]

        order_te = np.argsort(te_abs_pair)
        sel_te_nearest = []
        for idx_local in order_te[:6]:
            g_idx = int(te_idx_pair[idx_local])
            sel_te_nearest.append({
                "test_idx": g_idx,
                "true_class": CIFAR10_CLASSES[int(y_te[g_idx])],
                "pred_class": CIFAR10_CLASSES[int(te_preds_svm[g_idx])],
                "ovo_score": float(s_te[g_idx]),
                "abs_score": float(abs(s_te[g_idx])),
                "is_correct": bool(te_preds_svm[g_idx] == y_te[g_idx]),
            })

        prefix = f"pair{rank}_{CIFAR10_CLASSES[c1]}_{CIFAR10_CLASSES[c2]}"
        sv_img_idxs = [t[1] for t in sel_sv_c1[:2]] + [t[1] for t in sel_sv_c2[:2]]
        te_img_idxs = [d["test_idx"] for d in sel_te_nearest[:4]]
        npz_payload[f"{prefix}_sv_imgs"] = q4_x[sv_img_idxs].numpy()
        npz_payload[f"{prefix}_te_imgs"] = test_x[te_img_idxs].numpy()

        mu1 = X_tr[y_tr == c1].mean(axis=0)
        mu2 = X_tr[y_tr == c2].mean(axis=0)
        centroid_dist = float(np.linalg.norm(mu1 - mu2))
        centroid_cos = float(np.dot(mu1, mu2) / (np.linalg.norm(mu1) * np.linalg.norm(mu2) + 1e-12))

        pair_info = {
            "rank": rank + 1,
            "class_1": CIFAR10_CLASSES[c1],
            "class_2": CIFAR10_CLASSES[c2],
            "c1_id": c1,
            "c2_id": c2,
            "test_errors_c1_to_c2": err_12,
            "test_errors_c2_to_c1": err_21,
            "test_symmetric_errors": sym_err,
            "ovo_binary_test_errors": ovo_binary_err,
            "n_active_sv_c1": len(sv_c1_list),
            "n_active_sv_c2": len(sv_c2_list),
            "n_active_sv_total": len(sv_c1_list) + len(sv_c2_list),
            "active_sv_frac_of_pair_train": float((len(sv_c1_list) + len(sv_c2_list)) / n_pair_train),
            "centroid_l2_dist": centroid_dist,
            "centroid_cosine_sim": centroid_cos,
            "test_median_abs_score_correct": float(np.median(te_abs_pair[te_is_correct])),
            "test_median_abs_score_pair_err": float(np.median(te_abs_pair[te_is_pair_err])) if te_is_pair_err.any() else 0.0,
            "frac_pair_errors_within_margin_1": float((te_abs_pair[te_is_pair_err] <= 1.0).mean()) if te_is_pair_err.any() else 0.0,
            "selected_svs": [
                {
                    "q4_train_idx": t[1],
                    "true_class": CIFAR10_CLASSES[c1],
                    "pred_class": CIFAR10_CLASSES[int(tr_preds_svm[t[1]])],
                    "ovo_score": t[2],
                    "dual_coef": t[3],
                } for t in sel_sv_c1[:2]
            ] + [
                {
                    "q4_train_idx": t[1],
                    "true_class": CIFAR10_CLASSES[c2],
                    "pred_class": CIFAR10_CLASSES[int(tr_preds_svm[t[1]])],
                    "ovo_score": t[2],
                    "dual_coef": t[3],
                } for t in sel_sv_c2[:2]
            ],
            "nearest_test_examples": sel_te_nearest,
        }
        q4b_pairs.append(pair_info)

        print(f"  Pair #{rank+1}: {CIFAR10_CLASSES[c1]} vs {CIFAR10_CLASSES[c2]} | "
              f"SymErr={sym_err} ({err_12}+{err_21}, OvO bin err={ovo_binary_err}) | "
              f"Active SVs={len(sv_c1_list)}+{len(sv_c2_list)} ({(len(sv_c1_list)+len(sv_c2_list))/n_pair_train*100:.1f}%) | "
              f"Med|f| correct={pair_info['test_median_abs_score_correct']:.2f} vs err={pair_info['test_median_abs_score_pair_err']:.2f}")

    all_pair_dists = []
    for i in range(10):
        for j in range(i + 1, 10):
            d = float(np.linalg.norm(X_tr[y_tr == i].mean(axis=0) - X_tr[y_tr == j].mean(axis=0)))
            all_pair_dists.append({"pair": f"{CIFAR10_CLASSES[i]}-{CIFAR10_CLASSES[j]}", "l2_dist": d})
    all_pair_dists.sort(key=lambda x: x["l2_dist"])

    np.savez("logs/q4_visual_samples.npz", **npz_payload)

    # ==========================================================
    # Q4(c): Unsupervised Clustering on the EXACT SAME DAE_d512 Representation
    # ==========================================================
    print("\n[Q4(c)] Running unsupervised clustering model selection (fit on Q4-train, select on val)...")
    K_grid = [6, 8, 10, 12, 14]
    cluster_methods = ["KMeans", "GMM_diag", "GMM_spherical"]
    cluster_sweep = []
    best_val_sil = -2.0
    best_cl_entry = None
    best_cl_model = None

    for method in cluster_methods:
        for K in K_grid:
            t0 = time.time()
            if method == "KMeans":
                cl = KMeans(n_clusters=K, n_init=10, random_state=SEED)
            elif method == "GMM_diag":
                cl = GaussianMixture(n_components=K, covariance_type="diag", n_init=3, random_state=SEED)
            else:
                cl = GaussianMixture(n_components=K, covariance_type="spherical", n_init=3, random_state=SEED)

            cl.fit(X_tr)
            tr_labels = cl.predict(X_tr)
            va_labels = cl.predict(X_va)

            tr_sil = float(silhouette_score(X_tr, tr_labels))
            va_sil = float(silhouette_score(X_va, va_labels))
            va_db = float(davies_bouldin_score(X_va, va_labels))
            elapsed = time.time() - t0

            entry = {
                "method": method,
                "K": K,
                "train_silhouette": tr_sil,
                "val_silhouette": va_sil,
                "val_davies_bouldin": va_db,
                "elapsed_sec": elapsed,
            }
            cluster_sweep.append(entry)
            print(f"  {method:<14} K={K:2d} | tr_sil={tr_sil:.4f} | val_sil={va_sil:.4f} | "
                  f"val_DB={va_db:.4f} | {elapsed:4.1f}s")

            if va_sil > best_val_sil:
                best_val_sil = va_sil
                best_cl_entry = entry
                best_cl_model = cl

    print(f"\n[Q4(c)] Selected Clustering (unsupervised val Silhouette): "
          f"{best_cl_entry['method']}, K={best_cl_entry['K']} (Val Sil={best_cl_entry['val_silhouette']:.4f})")

    # Assign official test representations to clusters WITHOUT using test labels
    te_clusters = best_cl_model.predict(X_te)
    K_sel = best_cl_entry["K"]

    # Reveal test labels ONLY AFTER assignment
    test_ari = float(adjusted_rand_score(y_te, te_clusters))
    test_nmi = float(normalized_mutual_info_score(y_te, te_clusters))

    contingency = np.zeros((K_sel, 10), dtype=int)
    for cl_id, true_c in zip(te_clusters, y_te):
        contingency[cl_id, true_c] += 1

    dom_class = contingency.argmax(axis=1)
    cluster_order = np.argsort(dom_class)
    contingency_ordered = contingency[cluster_order]

    row_ind, col_ind = linear_sum_assignment(-contingency_ordered)
    hungarian_acc = float(contingency_ordered[row_ind, col_ind].sum() / len(y_te))

    per_class_comparison = []
    for c in range(10):
        col_counts = contingency_ordered[:, c]
        dom_cl = int(col_counts.argmax())
        class_concentration = float(col_counts[dom_cl] / col_counts.sum())
        dom_cl_purity = float(contingency_ordered[dom_cl, c] / contingency_ordered[dom_cl].sum())
        dom_cl_majority = CIFAR10_CLASSES[int(contingency_ordered[dom_cl].argmax())]
        per_class_comparison.append({
            "class": CIFAR10_CLASSES[c],
            "svm_test_recall": svm_per_class_recall[CIFAR10_CLASSES[c]],
            "dominant_cluster": dom_cl,
            "dominant_cluster_majority_class": dom_cl_majority,
            "class_concentration_in_dom_cluster": class_concentration,
            "dom_cluster_purity_for_class": dom_cl_purity,
            "gap_svm_minus_purity": float(svm_per_class_recall[CIFAR10_CLASSES[c]] - dom_cl_purity),
            "gap_svm_minus_concentration": float(svm_per_class_recall[CIFAR10_CLASSES[c]] - class_concentration),
        })

    pair_disagreements = []
    for i in range(10):
        pi = contingency_ordered[:, i] / contingency_ordered[:, i].sum()
        for j in range(i + 1, 10):
            pj = contingency_ordered[:, j] / contingency_ordered[:, j].sum()
            co_cluster_prob = float(np.dot(pi, pj))
            svm_pair_err_rate = float((svm_cm[i, j] + svm_cm[j, i]) / 2000.0)
            pair_disagreements.append({
                "pair": f"{CIFAR10_CLASSES[i]}-{CIFAR10_CLASSES[j]}",
                "svm_pair_errors": int(svm_cm[i, j] + svm_cm[j, i]),
                "svm_pair_err_rate": svm_pair_err_rate,
                "co_cluster_prob": co_cluster_prob,
                "diff_cocluster_minus_svm_err": float(co_cluster_prob - svm_pair_err_rate),
            })
    pair_disagreements_by_cocluster = sorted(pair_disagreements, key=lambda d: d["co_cluster_prob"], reverse=True)

    out = {
        "seed": SEED,
        "representation": "Fixed 512-dim unsupervised latent features from Q3(b) DAE_d512, StandardScaler fit on Q4 5k stratified train subset",
        "q4_train_size": int(len(X_tr)),
        "val_size": int(len(X_va)),
        "test_size": int(len(X_te)),
        "svm_tol": 5e-3,
        "q4a": {
            "sweep": sweep_results,
            "selected": best_entry,
            "test_acc": svm_test_acc,
            "test_per_class_recall": svm_per_class_recall,
            "test_confusion_matrix": svm_cm.tolist(),
        },
        "q4b": {
            "hard_pairs": q4b_pairs,
            "closest_5_class_centroids": all_pair_dists[:5],
            "farthest_5_class_centroids": all_pair_dists[-5:],
        },
        "q4c": {
            "selection_criterion": "Unsupervised validation Silhouette score (zero labels used)",
            "sweep": cluster_sweep,
            "selected": best_cl_entry,
            "test_ari": test_ari,
            "test_nmi": test_nmi,
            "test_hungarian_acc": hungarian_acc,
            "contingency_table_ordered": contingency_ordered.tolist(),
            "per_class_comparison": per_class_comparison,
            "top_co_clustered_pairs": pair_disagreements_by_cocluster[:10],
        },
    }

    with open("logs/q4_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n======================== Q4(a) SVM SWEEP SUMMARY ========================")
    print(f"{'Kernel':<8} {'C':>7} {'TrainAcc':>9} {'ValAcc':>9} {'SV_Frac':>9} {'n_SV':>6}")
    for e in sweep_results:
        star = "*" if (e["kernel"] == best_entry["kernel"] and e["C"] == best_entry["C"]) else " "
        print(f"{e['kernel']+star:<8} {e['C']:>7g} {e['train_acc']*100:>8.2f}% "
              f"{e['val_acc']*100:>8.2f}% {e['sv_fraction']*100:>8.2f}% {e['n_sv']:>6d}")
    print(f"--> Selected: {best_entry['kernel']} (C={best_entry['C']}) | Official Test Acc = {svm_test_acc*100:.2f}%")

    print("\n======================== Q4(c) CLUSTERING SUMMARY ========================")
    print(f"Selected: {best_cl_entry['method']} (K={K_sel}) | Test ARI={test_ari:.4f} | "
          f"Test NMI={test_nmi:.4f} | Hungarian Acc={hungarian_acc*100:.2f}%")
    print("\nTest Contingency Table (rows=clusters, cols=classes):")
    hdr = "Cl\\Cls " + " ".join(f"{c[:4]:>5}" for c in CIFAR10_CLASSES) + "   Sum"
    print(hdr)
    for r in range(K_sel):
        row_s = " ".join(f"{contingency_ordered[r, c]:>5d}" for c in range(10))
        print(f"  C{r:<3d} {row_s} {contingency_ordered[r].sum():>5d}")

    print("\n--- Per-Class: SVM Recall vs Clustering Concentration & Purity ---")
    print(f"{'Class':<11} {'SVM_Rec':>8} {'DomCl':>6} {'MajCls':<10} {'Conc%':>7} {'Pur%':>7}")
    for d in per_class_comparison:
        print(f"{d['class']:<11} {d['svm_test_recall']*100:>7.2f}%   C{d['dominant_cluster']:<3d} "
              f"{d['dominant_cluster_majority_class']:<10} {d['class_concentration_in_dom_cluster']*100:>6.2f}% "
              f"{d['dom_cluster_purity_for_class']*100:>6.2f}%")

    print("\n--- Top 6 Co-Clustered Class Pairs vs SVM Pairwise Error ---")
    for d in pair_disagreements_by_cocluster[:6]:
        print(f"  {d['pair']:<18} | CoClusterProb={d['co_cluster_prob']*100:5.2f}% | "
              f"SVM_PairErr={d['svm_pair_err_rate']*100:5.2f}% ({d['svm_pair_errors']} errs)")
    print("Saved full logs to logs/q4_results.json and visuals to logs/q4_visual_samples.npz")


if __name__ == "__main__":
    main()
