import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from utils import (
    SEED, CIFAR10_CLASSES, set_seed, load_cifar10_tensors,
    apply_pixel_perm, apply_patch_perm, CIFAR10TensorDataset,
    count_parameters, compute_ece
)
from models import MLPOpt, CNNClean


@torch.no_grad()
def evaluate_detailed(model, loader, device):
    """Return loss, acc, ECE, confidence stats (correct vs wrong), per-class acc, and confusion matrix."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    all_probs, all_targets = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct_mask = (preds == targets)
    wrong_mask = ~correct_mask

    acc = float(correct_mask.mean())
    avg_loss = float(total_loss / len(targets))
    ece, bin_stats = compute_ece(probs, targets, n_bins=15)

    cm = confusion_matrix(targets, preds, labels=list(range(10)))
    per_class_acc = {
        CIFAR10_CLASSES[c]: float(cm[c, c] / cm[c].sum()) for c in range(10)
    }

    # Top 8 off-diagonal confused (true -> pred) pairs
    off_pairs = []
    for i in range(10):
        for j in range(10):
            if i != j:
                off_pairs.append((int(cm[i, j]), CIFAR10_CLASSES[i], CIFAR10_CLASSES[j]))
    off_pairs.sort(reverse=True)
    top_confusions = [
        {"true": t, "pred": p, "count": cnt} for cnt, t, p in off_pairs[:8]
    ]

    # Histogram of confidences for correct vs wrong (10 bins in [0, 1])
    hist_edges = np.linspace(0.0, 1.0, 11)
    corr_hist, _ = np.histogram(confs[correct_mask], bins=hist_edges)
    wrong_hist, _ = np.histogram(confs[wrong_mask], bins=hist_edges)

    return {
        "loss": avg_loss,
        "acc": acc,
        "ece": ece,
        "mean_conf_all": float(confs.mean()),
        "mean_conf_correct": float(confs[correct_mask].mean()) if correct_mask.any() else 0.0,
        "mean_conf_wrong": float(confs[wrong_mask].mean()) if wrong_mask.any() else 0.0,
        "frac_high_conf_errors_90": float(((confs >= 0.90) & wrong_mask).mean()),
        "frac_errors_with_conf_90": float((confs[wrong_mask] >= 0.90).mean()) if wrong_mask.any() else 0.0,
        "per_class_acc": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions,
        "ece_bins": bin_stats,
        "conf_hist_correct": corr_hist.tolist(),
        "conf_hist_wrong": wrong_hist.tolist(),
    }


@torch.no_grad()
def evaluate_quick(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def train_q2_model(name, model, train_x, train_y, val_x, val_y, test_x, test_y,
                   mean, std, epochs=50, batch_size=256, lr=1e-3, weight_decay=1e-4, device="cuda"):
    set_seed(SEED)
    model = model.to(device)
    n_params = count_parameters(model)
    print(f"\n[Q2] Training {name} | Params: {n_params:,}")

    train_ds = CIFAR10TensorDataset(train_x, train_y, mean=mean, std=std, augment=False)
    val_ds = CIFAR10TensorDataset(val_x, val_y, mean=mean, std=std, augment=False)
    test_ds = CIFAR10TensorDataset(test_x, test_y, mean=mean, std=std, augment=False)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_epoch = -1
    ckpt_path = f"checkpoints/q2_{name}.pt"
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, running_correct, n_seen = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            running_correct += (logits.argmax(dim=1) == y).sum().item()
            n_seen += y.size(0)

        scheduler.step()
        tr_loss = running_loss / n_seen
        tr_acc = running_correct / n_seen
        va_loss, va_acc = evaluate_quick(model, val_loader, device)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        if epoch in [1, 10, 25, 40, epochs]:
            print(f"  Epoch {epoch:02d}/{epochs} | tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:.2f}% | "
                  f"val_loss={va_loss:.4f} val_acc={va_acc*100:.2f}%")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_metrics = evaluate_detailed(model, test_loader, device)
    elapsed = time.time() - t0
    print(f"  --> {name} DONE ({elapsed:.1f}s) | Best Val={best_val_acc*100:.2f}% (ep {best_epoch}) | "
          f"Test Acc={test_metrics['acc']*100:.2f}% | ECE={test_metrics['ece']:.4f} | "
          f"Conf(Wrong)={test_metrics['mean_conf_wrong']*100:.2f}%")

    return {
        "name": name,
        "params": n_params,
        "reused_from": None,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_train_acc": history["train_acc"][-1],
        "elapsed_sec": elapsed,
        "history": history,
        "test_metrics": test_metrics,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    train_x, train_y, val_x, val_y, test_x, test_y, splits, meta = load_cifar10_tensors("data")
    mean, std = meta["mean"], meta["std"]
    pixel_perm = meta["pixel_perm"]
    patch8_perm = meta["patch8_perm"]

    # Build transformed datasets (same transformation applied to train, val, and test)
    tr_perm1 = apply_pixel_perm(train_x, pixel_perm)
    va_perm1 = apply_pixel_perm(val_x, pixel_perm)
    te_perm1 = apply_pixel_perm(test_x, pixel_perm)

    tr_patch8 = apply_patch_perm(train_x, patch8_perm, patch_size=8)
    va_patch8 = apply_patch_perm(val_x, patch8_perm, patch_size=8)
    te_patch8 = apply_patch_perm(test_x, patch8_perm, patch_size=8)

    results = {}

    # 1. Reuse MLP_Opt from Q1(a) for Q2(a) clean baseline
    print("\n[Q2(a)] Reusing MLP_Opt checkpoint from Q1(a)...")
    with open("logs/q1_results.json", "r") as f:
        q1_log = json.load(f)
    mlp_q1 = q1_log["q1a"]["MLP_Opt"]

    mlp_clean = MLPOpt(dropout=0.0).to(device)
    mlp_clean.load_state_dict(torch.load("checkpoints/q1a_MLP_Opt.pt", map_location=device))
    clean_test_loader = DataLoader(
        CIFAR10TensorDataset(test_x, test_y, mean=mean, std=std, augment=False),
        batch_size=512, shuffle=False, num_workers=2, pin_memory=True
    )
    mlp_clean_metrics = evaluate_detailed(mlp_clean, clean_test_loader, device)
    print(f"  --> Reused MLP_Opt | Params={count_parameters(mlp_clean):,} | "
          f"Test Acc={mlp_clean_metrics['acc']*100:.2f}% | ECE={mlp_clean_metrics['ece']:.4f} | "
          f"Conf(Wrong)={mlp_clean_metrics['mean_conf_wrong']*100:.2f}%")
    results["MLP_Clean"] = {
        "name": "MLP_Clean",
        "params": count_parameters(mlp_clean),
        "reused_from": "Q1(a) MLP_Opt (checkpoints/q1a_MLP_Opt.pt)",
        "best_epoch": mlp_q1["best_epoch"],
        "best_val_acc": mlp_q1["best_val_acc"],
        "final_train_acc": mlp_q1["final_train_acc"],
        "elapsed_sec": 0.0,
        "history": mlp_q1["history"],
        "test_metrics": mlp_clean_metrics,
    }

    # 2. Q2(a): Train CNN_Clean (reused later in Q3(b) and Q4)
    results["CNN_Clean"] = train_q2_model(
        "CNN_Clean", CNNClean(),
        train_x, train_y, val_x, val_y, test_x, test_y, mean, std, device=device
    )

    # 3. Q2(b): 1x1 Pixel Permutation (same pixel values, destroyed spatial structure)
    results["MLP_Perm1x1"] = train_q2_model(
        "MLP_Perm1x1", MLPOpt(dropout=0.0),
        tr_perm1, train_y, va_perm1, val_y, te_perm1, test_y, mean, std, device=device
    )
    results["CNN_Perm1x1"] = train_q2_model(
        "CNN_Perm1x1", CNNClean(),
        tr_perm1, train_y, va_perm1, val_y, te_perm1, test_y, mean, std, device=device
    )

    # 4. Q2(c): 8x8 Patch Permutation (preserved local texture/edges, destroyed global geometry)
    results["MLP_Patch8"] = train_q2_model(
        "MLP_Patch8", MLPOpt(dropout=0.0),
        tr_patch8, train_y, va_patch8, val_y, te_patch8, test_y, mean, std, device=device
    )
    results["CNN_Patch8"] = train_q2_model(
        "CNN_Patch8", CNNClean(),
        tr_patch8, train_y, va_patch8, val_y, te_patch8, test_y, mean, std, device=device
    )

    with open("logs/q2_results.json", "w") as f:
        json.dump({"seed": SEED, "models": results}, f, indent=2)

    print("\n======================== Q2 SUMMARY ========================")
    print(f"{'Model':<14} {'Params':>9} {'BestVal':>8} {'TestAcc':>8} {'ECE':>7} {'ConfCor':>8} {'ConfWrg':>8} {'HiConfErr':>10}")
    for k in ["MLP_Clean", "CNN_Clean", "MLP_Perm1x1", "CNN_Perm1x1", "MLP_Patch8", "CNN_Patch8"]:
        r = results[k]
        m = r["test_metrics"]
        print(f"{k:<14} {r['params']:>9,} {r['best_val_acc']*100:>7.2f}% {m['acc']*100:>7.2f}% "
              f"{m['ece']:>7.4f} {m['mean_conf_correct']*100:>7.2f}% {m['mean_conf_wrong']*100:>7.2f}% "
              f"{m['frac_errors_with_conf_90']*100:>9.2f}%")

    print("\n--- CNN Per-Class Test Accuracy Across Conditions ---")
    print(f"{'Class':<12} {'Clean':>8} {'Patch8':>8} {'Perm1x1':>8} {'Drop(C->P8)':>12} {'Drop(P8->P1)':>13}")
    for c in CIFAR10_CLASSES:
        a_c = results["CNN_Clean"]["test_metrics"]["per_class_acc"][c] * 100
        a_p8 = results["CNN_Patch8"]["test_metrics"]["per_class_acc"][c] * 100
        a_p1 = results["CNN_Perm1x1"]["test_metrics"]["per_class_acc"][c] * 100
        print(f"{c:<12} {a_c:>7.2f}% {a_p8:>7.2f}% {a_p1:>7.2f}% {a_p8-a_c:>+11.2f}% {a_p1-a_p8:>+12.2f}%")

    print("\n--- Top 5 Confused Pairs (CNN_Clean vs CNN_Patch8) ---")
    print("CNN_Clean :", [(d["true"] + "->" + d["pred"], d["count"]) for d in results["CNN_Clean"]["test_metrics"]["top_confusions"][:5]])
    print("CNN_Patch8:", [(d["true"] + "->" + d["pred"], d["count"]) for d in results["CNN_Patch8"]["test_metrics"]["top_confusions"][:5]])
    print("Saved full logs to logs/q2_results.json")


if __name__ == "__main__":
    main()
