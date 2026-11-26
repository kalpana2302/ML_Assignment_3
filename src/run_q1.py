import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils import (
    SEED, set_seed, load_cifar10_tensors, CIFAR10TensorDataset, count_parameters
)
from models import MLPPlain, MLPOpt, MLPCapacity


@torch.no_grad()
def evaluate_classifier(model, loader, device):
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


def train_q1a_model(name, model, train_loader, val_loader, test_loader,
                    epochs=50, lr=1e-3, weight_decay=1e-4, device="cuda"):
    print(f"\n[Q1(a)] Training {name} | Params: {count_parameters(model):,}")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_epoch = -1
    ckpt_path = f"checkpoints/q1a_{name}.pt"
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
        va_loss, va_acc = evaluate_classifier(model, val_loader, device)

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

    # Evaluate val-selected checkpoint ONCE on official test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_loss, test_acc = evaluate_classifier(model, test_loader, device)
    elapsed = time.time() - t0
    print(f"  --> {name} DONE ({elapsed:.1f}s) | Best Val={best_val_acc*100:.2f}% (ep {best_epoch}) | "
          f"Test Acc={test_acc*100:.2f}%")

    return {
        "name": name,
        "params": count_parameters(model),
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "test_loss": test_loss,
        "test_acc": test_acc,
        "elapsed_sec": elapsed,
        "history": history,
    }


def run_q1b_memorization(train_x, train_y, val_x, val_y, test_x, test_y, mean, std,
                         noise_rate=0.40, epochs=60, batch_size=256, lr=1e-3, device="cuda"):
    print(f"\n[Q1(b)] Running Memorization Trajectory Study (noise_rate={noise_rate*100:.0f}%, epochs={epochs})")
    set_seed(SEED)
    n_train = len(train_y)
    rng = np.random.RandomState(SEED)
    n_noisy = int(round(noise_rate * n_train))
    noisy_indices = rng.choice(n_train, size=n_noisy, replace=False)
    is_noisy = np.zeros(n_train, dtype=bool)
    is_noisy[noisy_indices] = True

    true_y_np = train_y.numpy().copy()
    corrupted_y_np = true_y_np.copy()
    for idx in noisy_indices:
        # Uniformly flip to one of the other 9 classes (strictly != true class)
        shift = rng.randint(1, 10)
        corrupted_y_np[idx] = (true_y_np[idx] + shift) % 10

    corrupted_y = torch.tensor(corrupted_y_np, dtype=torch.long)
    clean_mask = torch.tensor(~is_noisy, dtype=torch.bool)
    noisy_mask = torch.tensor(is_noisy, dtype=torch.bool)

    train_ds = CIFAR10TensorDataset(train_x, corrupted_y, mean=mean, std=std, augment=False)
    train_eval_ds = CIFAR10TensorDataset(train_x, train_y, mean=mean, std=std, augment=False)
    val_ds = CIFAR10TensorDataset(val_x, val_y, mean=mean, std=std, augment=False)
    test_ds = CIFAR10TensorDataset(test_x, test_y, mean=mean, std=std, augment=False)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, generator=g)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    model = MLPCapacity().to(device)
    print(f"  MLPCapacity Params: {count_parameters(model):,} | Clean train: {int(clean_mask.sum())} | Noisy train: {int(noisy_mask.sum())}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    ce_none = nn.CrossEntropyLoss(reduction="none")

    traj = {
        "epoch": [],
        "train_clean_acc": [],
        "train_clean_loss": [],
        "train_noisy_given_acc": [],
        "train_noisy_given_loss": [],
        "train_noisy_true_acc": [],
        "val_clean_acc": [],
        "val_clean_loss": [],
    }

    best_val_acc = -1.0
    best_epoch = -1
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        # Deterministic eval-mode pass over full train & val
        model.eval()
        all_logits = []
        with torch.no_grad():
            for x, _ in train_eval_loader:
                all_logits.append(model(x.to(device)).cpu())
        all_logits = torch.cat(all_logits, dim=0)
        preds = all_logits.argmax(dim=1)

        clean_acc = (preds[clean_mask] == train_y[clean_mask]).float().mean().item()
        clean_loss = ce_none(all_logits[clean_mask], train_y[clean_mask]).mean().item()
        noisy_given_acc = (preds[noisy_mask] == corrupted_y[noisy_mask]).float().mean().item()
        noisy_given_loss = ce_none(all_logits[noisy_mask], corrupted_y[noisy_mask]).mean().item()
        noisy_true_acc = (preds[noisy_mask] == train_y[noisy_mask]).float().mean().item()

        val_loss, val_acc = evaluate_classifier(model, val_loader, device)

        traj["epoch"].append(epoch)
        traj["train_clean_acc"].append(clean_acc)
        traj["train_clean_loss"].append(clean_loss)
        traj["train_noisy_given_acc"].append(noisy_given_acc)
        traj["train_noisy_given_loss"].append(noisy_given_loss)
        traj["train_noisy_true_acc"].append(noisy_true_acc)
        traj["val_clean_acc"].append(val_acc)
        traj["val_clean_loss"].append(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), "checkpoints/q1b_early_stop.pt")

        if epoch in [1, 3, 5, 8, 12, 20, 35, epochs]:
            print(f"  Ep {epoch:02d} | clean_tr={clean_acc*100:5.2f}% | noisy_TRUE={noisy_true_acc*100:5.2f}% | "
                  f"noisy_MEM={noisy_given_acc*100:5.2f}% | val_clean={val_acc*100:5.2f}%")

    torch.save(model.state_dict(), "checkpoints/q1b_final.pt")

    # Test evaluation: Early-stop (best val) vs Final memorized model
    model.load_state_dict(torch.load("checkpoints/q1b_early_stop.pt", map_location=device))
    early_test_loss, early_test_acc = evaluate_classifier(model, test_loader, device)

    model.load_state_dict(torch.load("checkpoints/q1b_final.pt", map_location=device))
    final_test_loss, final_test_acc = evaluate_classifier(model, test_loader, device)

    peak_noisy_true_ep = int(np.argmax(traj["train_noisy_true_acc"])) + 1
    peak_noisy_true_val = float(max(traj["train_noisy_true_acc"]))

    print(f"  --> Q1(b) DONE ({time.time()-t0:.1f}s)")
    print(f"      Peak val_clean_acc: {best_val_acc*100:.2f}% at epoch {best_epoch} (Test Acc: {early_test_acc*100:.2f}%)")
    print(f"      Peak noisy_TRUE_acc: {peak_noisy_true_val*100:.2f}% at epoch {peak_noisy_true_ep}")
    print(f"      Final ep {epochs}: noisy_MEM={traj['train_noisy_given_acc'][-1]*100:.2f}%, "
          f"noisy_TRUE={traj['train_noisy_true_acc'][-1]*100:.2f}%, Test Acc={final_test_acc*100:.2f}%")

    return {
        "params": count_parameters(model),
        "noise_rate": noise_rate,
        "n_clean": int(clean_mask.sum()),
        "n_noisy": int(noisy_mask.sum()),
        "epochs": epochs,
        "lr": lr,
        "best_val_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "peak_noisy_true_epoch": peak_noisy_true_ep,
        "peak_noisy_true_acc": peak_noisy_true_val,
        "early_stop_test_acc": early_test_acc,
        "early_stop_test_loss": early_test_loss,
        "final_test_acc": final_test_acc,
        "final_test_loss": final_test_loss,
        "trajectory": traj,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    train_x, train_y, val_x, val_y, test_x, test_y, splits, meta = load_cifar10_tensors("data")
    mean, std = meta["mean"], meta["std"]
    print(f"Loaded CIFAR-10 | Split seed={SEED} | Train={len(train_y)} Val={len(val_y)} Test={len(test_y)}")
    print(f"Train mean={[round(m,4) for m in mean]} | std={[round(s,4) for s in std]}")

    val_ds = CIFAR10TensorDataset(val_x, val_y, mean=mean, std=std, augment=False)
    test_ds = CIFAR10TensorDataset(test_x, test_y, mean=mean, std=std, augment=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    q1a_specs = [
        ("MLP_Plain", lambda: MLPPlain(), False, 1e-4),
        ("MLP_Opt",   lambda: MLPOpt(dropout=0.0), False, 1e-4),
        ("MLP_Reg",   lambda: MLPOpt(dropout=0.25), False, 1e-2),
        ("MLP_Aug",   lambda: MLPOpt(dropout=0.0), True, 1e-4),
    ]

    q1a_results = {}
    for name, builder, augment, wd in q1a_specs:
        set_seed(SEED)
        train_ds = CIFAR10TensorDataset(train_x, train_y, mean=mean, std=std, augment=augment)
        g = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True, generator=g)
        res = train_q1a_model(
            name=name, model=builder(),
            train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
            epochs=50, lr=1e-3, weight_decay=wd, device=device
        )
        q1a_results[name] = res

    q1b_results = run_q1b_memorization(
        train_x, train_y, val_x, val_y, test_x, test_y, mean, std,
        noise_rate=0.40, epochs=60, batch_size=256, lr=1e-3, device=device
    )

    out = {"seed": SEED, "q1a": q1a_results, "q1b": q1b_results}
    with open("logs/q1_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n================ Q1(a) SUMMARY ================")
    print(f"{'Model':<12} {'Params':>9} {'FinalTr':>9} {'BestVal':>9} {'BestEp':>7} {'TestAcc':>9}")
    for name, r in q1a_results.items():
        print(f"{name:<12} {r['params']:>9,} {r['final_train_acc']*100:>8.2f}% "
              f"{r['best_val_acc']*100:>8.2f}% {r['best_epoch']:>7d} {r['test_acc']*100:>8.2f}%")

    print("\n================ Q1(b) SUMMARY ================")
    print(f"Params: {q1b_results['params']:,} | Noise: 40%")
    print(f"Peak Val Clean Acc   : {q1b_results['best_val_acc']*100:.2f}% (epoch {q1b_results['best_val_epoch']}) "
          f"-> Test Acc: {q1b_results['early_stop_test_acc']*100:.2f}%")
    print(f"Peak Noisy TRUE Acc  : {q1b_results['peak_noisy_true_acc']*100:.2f}% (epoch {q1b_results['peak_noisy_true_epoch']})")
    print(f"Final Ep60 Noisy MEM : {q1b_results['trajectory']['train_noisy_given_acc'][-1]*100:.2f}% | "
          f"Noisy TRUE: {q1b_results['trajectory']['train_noisy_true_acc'][-1]*100:.2f}% | "
          f"Test Acc: {q1b_results['final_test_acc']*100:.2f}%")
    print("Saved full logs to logs/q1_results.json")


if __name__ == "__main__":
    main()
