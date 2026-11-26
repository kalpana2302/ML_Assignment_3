import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

from utils import (
    SEED, CIFAR10_CLASSES, set_seed, load_cifar10_tensors,
    count_parameters, compute_ece
)
from models import CNNClean, ConvAutoencoder


def mse_to_psnr(mse: float) -> float:
    return float(10.0 * math.log10(1.0 / max(mse, 1e-12)))


def add_gaussian_noise(x: torch.Tensor, sigma: float, generator=None) -> torch.Tensor:
    if generator is not None:
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype) * sigma
    else:
        noise = torch.randn_like(x) * sigma
    return torch.clamp(x + noise, 0.0, 1.0)


@torch.no_grad()
def eval_ae_mse(model, x_in, x_target, batch_size=512, device="cuda"):
    model.eval()
    total_se, total_elems = 0.0, 0
    for i in range(0, len(x_in), batch_size):
        xb = x_in[i:i + batch_size].to(device)
        yb = x_target[i:i + batch_size].to(device)
        recon, _ = model(xb)
        total_se += ((recon - yb) ** 2).sum().item()
        total_elems += yb.numel()
    mse = total_se / total_elems
    return mse, mse_to_psnr(mse)


@torch.no_grad()
def reconstruct_all(model, x_in, batch_size=512, device="cuda"):
    model.eval()
    outs = []
    for i in range(0, len(x_in), batch_size):
        xb = x_in[i:i + batch_size].to(device)
        recon, _ = model(xb)
        outs.append(recon.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_all(model, x_in, batch_size=512, device="cuda"):
    model.eval()
    zs = []
    for i in range(0, len(x_in), batch_size):
        xb = x_in[i:i + batch_size].to(device)
        z = model.encode(xb)
        zs.append(z.cpu())
    return torch.cat(zs, dim=0)


@torch.no_grad()
def eval_fixed_cnn(cnn, x_01, y, mean, std, batch_size=512, device="cuda"):
    """Evaluate fixed Q2(a) CNN_Clean on [0,1] images using exact train mean/std normalization."""
    cnn.eval()
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    all_probs = []
    for i in range(0, len(x_01), batch_size):
        xb = (x_01[i:i + batch_size].to(device) - mean_t) / std_t
        yb = y[i:i + batch_size].to(device)
        logits = cnn(xb)
        total_loss += criterion(logits, yb).item()
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = y.numpy()
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct_mask = (preds == targets)
    ece, _ = compute_ece(probs, targets, n_bins=15)

    per_class = {
        CIFAR10_CLASSES[c]: float((preds[targets == c] == c).mean()) for c in range(10)
    }
    return {
        "loss": float(total_loss / len(targets)),
        "acc": float(correct_mask.mean()),
        "ece": float(ece),
        "mean_conf_correct": float(confs[correct_mask].mean()) if correct_mask.any() else 0.0,
        "mean_conf_wrong": float(confs[~correct_mask].mean()) if (~correct_mask).any() else 0.0,
        "per_class_acc": per_class,
        "preds": preds,
    }


def train_autoencoder(name, bottleneck_ch, train_x, val_x, val_in=None,
                      noise_sigma=0.0, epochs=40, batch_size=256, lr=1e-3, device="cuda"):
    """Train ConvAutoencoder (clean if noise_sigma==0 else denoising). GPU-resident for fast T4 training."""
    set_seed(SEED)
    model = ConvAutoencoder(bottleneck_ch=bottleneck_ch).to(device)
    n_params = count_parameters(model)
    print(f"\n[Q3] Training {name} (bottleneck_ch={bottleneck_ch}, latent_dim={model.latent_dim}) | "
          f"Params: {n_params:,} | noise_sigma={noise_sigma}")

    train_gpu = train_x.to(device)
    val_target_gpu = val_x.to(device)
    val_in_gpu = val_target_gpu if val_in is None else val_in.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    history = {"train_mse": [], "val_mse": [], "val_psnr": []}
    best_val_mse = float("inf")
    best_epoch = -1
    ckpt_path = f"checkpoints/q3_{name}.pt"
    n_train = len(train_gpu)
    g_perm = torch.Generator(device=device).manual_seed(SEED)
    g_noise = torch.Generator(device=device).manual_seed(SEED + 100)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g_perm, device=device)
        running_se, running_elems = 0.0, 0

        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            target = train_gpu[idx]
            inp = add_gaussian_noise(target, noise_sigma, generator=g_noise) if noise_sigma > 0 else target

            optimizer.zero_grad()
            recon, _ = model(inp)
            loss = criterion(recon, target)
            loss.backward()
            optimizer.step()

            running_se += loss.item() * target.numel()
            running_elems += target.numel()

        scheduler.step()
        tr_mse = running_se / running_elems
        va_mse, va_psnr = eval_ae_mse(model, val_in_gpu, val_target_gpu, batch_size=512, device=device)

        history["train_mse"].append(tr_mse)
        history["val_mse"].append(va_mse)
        history["val_psnr"].append(va_psnr)

        if va_mse < best_val_mse:
            best_val_mse = va_mse
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        if epoch in [1, 10, 20, 30, epochs]:
            print(f"  Epoch {epoch:02d}/{epochs} | tr_mse={tr_mse:.6f} | "
                  f"val_mse={va_mse:.6f} (PSNR={va_psnr:.2f} dB)")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    elapsed = time.time() - t0
    print(f"  --> {name} DONE ({elapsed:.1f}s) | Best Val MSE={best_val_mse:.6f} "
          f"(PSNR={mse_to_psnr(best_val_mse):.2f} dB, ep {best_epoch})")

    return model, {
        "name": name,
        "bottleneck_ch": bottleneck_ch,
        "latent_dim": model.latent_dim,
        "compression_ratio": round(3072.0 / model.latent_dim, 2),
        "params": n_params,
        "noise_sigma": noise_sigma,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "best_val_psnr": mse_to_psnr(best_val_mse),
        "elapsed_sec": elapsed,
        "history": history,
    }


def train_linear_probe(z_tr, y_tr, z_va, y_va, z_te, y_te, device="cuda"):
    """Tune L2 weight decay strictly on val set for a frozen-representation linear probe, then eval test once."""
    # Standardize using training representation stats only
    mu = z_tr.mean(dim=0, keepdim=True)
    sd = z_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    x_tr = ((z_tr - mu) / sd).to(device)
    x_va = ((z_va - mu) / sd).to(device)
    x_te = ((z_te - mu) / sd).to(device)
    y_tr_g = y_tr.to(device)
    y_va_g = y_va.to(device)
    y_te_g = y_te.to(device)

    in_dim = x_tr.shape[1]
    wd_grid = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
    sweep = []
    best_val_acc = -1.0
    best_wd = None
    best_state = None
    criterion = nn.CrossEntropyLoss()

    for wd in wd_grid:
        set_seed(SEED)
        head = nn.Linear(in_dim, 10).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        g = torch.Generator(device=device).manual_seed(SEED)
        n = len(x_tr)
        best_ep_va = -1.0
        best_ep_state = None

        for ep in range(1, 31):
            head.train()
            perm = torch.randperm(n, generator=g, device=device)
            for i in range(0, n, 512):
                idx = perm[i:i + 512]
                opt.zero_grad()
                loss = criterion(head(x_tr[idx]), y_tr_g[idx])
                loss.backward()
                opt.step()
            sched.step()

            head.eval()
            with torch.no_grad():
                va_acc = (head(x_va).argmax(dim=1) == y_va_g).float().mean().item()
            if va_acc > best_ep_va:
                best_ep_va = va_acc
                best_ep_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        head.load_state_dict({k: v.to(device) for k, v in best_ep_state.items()})
        head.eval()
        with torch.no_grad():
            tr_acc = (head(x_tr).argmax(dim=1) == y_tr_g).float().mean().item()
        sweep.append({"weight_decay": wd, "train_acc": tr_acc, "val_acc": best_ep_va})

        if best_ep_va > best_val_acc:
            best_val_acc = best_ep_va
            best_wd = wd
            best_state = best_ep_state

    # Evaluate selected probe ONCE on official test set
    head = nn.Linear(in_dim, 10).to(device)
    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        tr_acc_sel = (head(x_tr).argmax(dim=1) == y_tr_g).float().mean().item()
        te_logits = head(x_te)
        te_acc = (te_logits.argmax(dim=1) == y_te_g).float().mean().item()

    return {
        "best_wd": best_wd,
        "train_acc": tr_acc_sel,
        "val_acc": best_val_acc,
        "test_acc": te_acc,
        "sweep": sweep,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    train_x, train_y, val_x, val_y, test_x, test_y, splits, meta = load_cifar10_tensors("data")
    mean, std = meta["mean"], meta["std"]

    # ==========================================================
    # Q3(a): Three Clean ConvAutoencoders differing ONLY in bottleneck capacity
    # ==========================================================
    bottleneck_specs = [
        ("AE_d32",  2),   # 4x4x2  =  32 latent dims (96x compression)
        ("AE_d128", 8),   # 4x4x8  = 128 latent dims (24x compression)
        ("AE_d512", 32),  # 4x4x32 = 512 latent dims ( 6x compression)
    ]

    ae_models = {}
    q3a_results = {}
    for name, bch in bottleneck_specs:
        model, info = train_autoencoder(
            name=name, bottleneck_ch=bch,
            train_x=train_x, val_x=val_x,
            noise_sigma=0.0, epochs=40, batch_size=256, lr=1e-3, device=device
        )
        ae_models[name] = model
        q3a_results[name] = info

    # Select best clean AE strictly by validation MSE
    selected_ae_name = min(q3a_results.keys(), key=lambda k: q3a_results[k]["best_val_mse"])
    selected_bch = q3a_results[selected_ae_name]["bottleneck_ch"]
    print(f"\n[Q3(a)] Validation-selected Clean AE: {selected_ae_name} "
          f"(Val MSE={q3a_results[selected_ae_name]['best_val_mse']:.6f})")

    # Evaluate test clean reconstruction error for all three (for Q3(a) selected & Q3(c) comparison)
    for name, model in ae_models.items():
        te_mse, te_psnr = eval_ae_mse(model, test_x, test_x, device=device)
        q3a_results[name]["test_clean_mse"] = te_mse
        q3a_results[name]["test_clean_psnr"] = te_psnr

    # ==========================================================
    # Q3(b): Gaussian Noise Corruption + Denoising AE + Fixed Q2(a) CNN
    # ==========================================================
    NOISE_SIGMA = 0.20
    g_val = torch.Generator().manual_seed(SEED + 2026)
    g_test = torch.Generator().manual_seed(SEED + 2027)
    val_x_noisy = add_gaussian_noise(val_x, NOISE_SIGMA, generator=g_val)
    test_x_noisy = add_gaussian_noise(test_x, NOISE_SIGMA, generator=g_test)

    noisy_input_test_mse = float(((test_x_noisy - test_x) ** 2).mean().item())
    print(f"\n[Q3(b)] Corruption: Additive Gaussian Noise sigma={NOISE_SIGMA} (clipped to [0,1])")
    print(f"        Raw noisy test MSE={noisy_input_test_mse:.6f} (PSNR={mse_to_psnr(noisy_input_test_mse):.2f} dB)")

    dae_name = f"DAE_d{16 * selected_bch}"
    dae_model, dae_info = train_autoencoder(
        name=dae_name, bottleneck_ch=selected_bch,
        train_x=train_x, val_x=val_x, val_in=val_x_noisy,
        noise_sigma=NOISE_SIGMA, epochs=40, batch_size=256, lr=1e-3, device=device
    )

    # Also measure DAE clean-input test reconstruction MSE (for Q3(c))
    dae_clean_te_mse, dae_clean_te_psnr = eval_ae_mse(dae_model, test_x, test_x, device=device)
    dae_info["test_clean_mse"] = dae_clean_te_mse
    dae_info["test_clean_psnr"] = dae_clean_te_psnr

    # Reconstruct noisy test set using (1) reused selected Clean AE, and (2) trained DAE
    sel_clean_ae = ae_models[selected_ae_name]
    recon_noisy_clean_ae = reconstruct_all(sel_clean_ae, test_x_noisy, device=device)
    recon_noisy_dae = reconstruct_all(dae_model, test_x_noisy, device=device)

    clean_ae_denoise_mse = float(((recon_noisy_clean_ae - test_x) ** 2).mean().item())
    dae_denoise_mse = float(((recon_noisy_dae - test_x) ** 2).mean().item())

    # Load FIXED Q2(a) CNN_Clean classifier
    print("\n[Q3(b)] Loading fixed CNN_Clean from Q2(a) (checkpoints/q2_CNN_Clean.pt)...")
    cnn_fixed = CNNClean().to(device)
    cnn_fixed.load_state_dict(torch.load("checkpoints/q2_CNN_Clean.pt", map_location=device))

    eval_clean_ref = eval_fixed_cnn(cnn_fixed, test_x, test_y, mean, std, device=device)
    eval_corrupted = eval_fixed_cnn(cnn_fixed, test_x_noisy, test_y, mean, std, device=device)
    eval_recon_clean_ae = eval_fixed_cnn(cnn_fixed, recon_noisy_clean_ae, test_y, mean, std, device=device)
    eval_recon_dae = eval_fixed_cnn(cnn_fixed, recon_noisy_dae, test_y, mean, std, device=device)

    # Also evaluate fixed CNN on clean-AE reconstructions of CLEAN test images (control: reconstruction bottleneck loss)
    recon_clean_clean_ae = reconstruct_all(sel_clean_ae, test_x, device=device)
    eval_clean_via_ae = eval_fixed_cnn(cnn_fixed, recon_clean_clean_ae, test_y, mean, std, device=device)

    # Save qualitative samples for report figure (1 image from each of first 8 classes)
    sample_idx = []
    for c in range(8):
        idx = int((test_y == c).nonzero(as_tuple=False)[0].item())
        sample_idx.append(idx)
    sample_idx_t = torch.tensor(sample_idx, dtype=torch.long)
    np.savez(
        "logs/q3_visual_samples.npz",
        indices=np.array(sample_idx),
        labels=test_y[sample_idx_t].numpy(),
        clean=test_x[sample_idx_t].numpy(),
        noisy=test_x_noisy[sample_idx_t].numpy(),
        recon_d32=reconstruct_all(ae_models["AE_d32"], test_x[sample_idx_t], device=device).numpy(),
        recon_d128=reconstruct_all(ae_models["AE_d128"], test_x[sample_idx_t], device=device).numpy(),
        recon_d512=reconstruct_all(ae_models["AE_d512"], test_x[sample_idx_t], device=device).numpy(),
        denoise_clean_ae=recon_noisy_clean_ae[sample_idx_t].numpy(),
        denoise_dae=recon_noisy_dae[sample_idx_t].numpy(),
        pred_clean=eval_clean_ref["preds"][sample_idx],
        pred_noisy=eval_corrupted["preds"][sample_idx],
        pred_clean_ae=eval_recon_clean_ae["preds"][sample_idx],
        pred_dae=eval_recon_dae["preds"][sample_idx],
    )

    # Strip raw per-sample preds before JSON dump
    def strip_preds(d):
        return {k: v for k, v in d.items() if k != "preds"}

    q3b_results = {
        "corruption": "Additive Gaussian noise clipped to [0, 1]",
        "noise_sigma": NOISE_SIGMA,
        "reused_classifier": "Q2(a) CNN_Clean (checkpoints/q2_CNN_Clean.pt)",
        "reused_clean_ae": f"Q3(a) {selected_ae_name} (checkpoints/q3_{selected_ae_name}.pt)",
        "dae_model": dae_info,
        "test_mse_vs_clean": {
            "corrupted_input": noisy_input_test_mse,
            "clean_ae_recon_of_corrupted": clean_ae_denoise_mse,
            "dae_recon_of_corrupted": dae_denoise_mse,
        },
        "test_psnr_vs_clean": {
            "corrupted_input": mse_to_psnr(noisy_input_test_mse),
            "clean_ae_recon_of_corrupted": mse_to_psnr(clean_ae_denoise_mse),
            "dae_recon_of_corrupted": mse_to_psnr(dae_denoise_mse),
        },
        "fixed_cnn_eval": {
            "clean_reference": strip_preds(eval_clean_ref),
            "clean_via_clean_ae": strip_preds(eval_clean_via_ae),
            "corrupted_images": strip_preds(eval_corrupted),
            "clean_ae_reconstructions": strip_preds(eval_recon_clean_ae),
            "dae_reconstructions": strip_preds(eval_recon_dae),
        },
    }

    # ==========================================================
    # Q3(c): Frozen Encoder Linear Probes (No Fine-Tuning) vs Reconstruction Quality
    # ==========================================================
    print("\n[Q3(c)] Evaluating frozen encoder representations via L2-tuned linear probes...")
    all_encoders = [
        ("AE_d32",  ae_models["AE_d32"],  q3a_results["AE_d32"]),
        ("AE_d128", ae_models["AE_d128"], q3a_results["AE_d128"]),
        ("AE_d512", ae_models["AE_d512"], q3a_results["AE_d512"]),
        (dae_name,  dae_model,            dae_info),
    ]

    q3c_results = {}
    for name, enc_model, info in all_encoders:
        t0 = time.time()
        z_tr = encode_all(enc_model, train_x, device=device)
        z_va = encode_all(enc_model, val_x, device=device)
        z_te = encode_all(enc_model, test_x, device=device)
        probe = train_linear_probe(z_tr, train_y, z_va, val_y, z_te, test_y, device=device)
        q3c_results[name] = {
            "latent_dim": info["latent_dim"],
            "params": info["params"],
            "val_recon_mse": info["best_val_mse"],
            "test_clean_mse": info["test_clean_mse"],
            "test_clean_psnr": info["test_clean_psnr"],
            "probe_best_wd": probe["best_wd"],
            "probe_train_acc": probe["train_acc"],
            "probe_val_acc": probe["val_acc"],
            "probe_test_acc": probe["test_acc"],
            "probe_sweep": probe["sweep"],
        }
        print(f"  --> {name:<9} | dim={info['latent_dim']:>3d} | Test Clean MSE={info['test_clean_mse']:.6f} "
              f"(PSNR={info['test_clean_psnr']:.2f} dB) | Probe Val={probe['val_acc']*100:.2f}% | "
              f"Probe Test={probe['test_acc']*100:.2f}% (wd={probe['best_wd']}, {time.time()-t0:.1f}s)")

    out = {
        "seed": SEED,
        "selected_clean_ae": selected_ae_name,
        "q3a": q3a_results,
        "q3b": q3b_results,
        "q3c": q3c_results,
    }
    with open("logs/q3_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n======================== Q3(a) SUMMARY ========================")
    print(f"{'Model':<10} {'Latent':>7} {'Comp':>6} {'Params':>9} {'ValMSE':>10} {'ValPSNR':>9} {'TestMSE':>10} {'TestPSNR':>9}")
    for name, r in q3a_results.items():
        tag = "*" if name == selected_ae_name else " "
        print(f"{name+tag:<10} {r['latent_dim']:>7d} {r['compression_ratio']:>5.0f}x {r['params']:>9,} "
              f"{r['best_val_mse']:>10.6f} {r['best_val_psnr']:>8.2f}dB "
              f"{r['test_clean_mse']:>10.6f} {r['test_clean_psnr']:>8.2f}dB")

    print("\n======================== Q3(b) SUMMARY ========================")
    print(f"Corruption: Gaussian noise sigma={NOISE_SIGMA} | Fixed Classifier: Q2(a) CNN_Clean")
    print(f"{'Input Condition':<28} {'MSE vs Clean':>13} {'PSNR':>8} {'CNN TestAcc':>12} {'ECE':>8}")
    rows_b = [
        ("Clean Test (Reference)", 0.0, float("inf"), eval_clean_ref),
        ("Clean -> Clean AE Recon", q3a_results[selected_ae_name]["test_clean_mse"],
         q3a_results[selected_ae_name]["test_clean_psnr"], eval_clean_via_ae),
        ("Corrupted (sigma=0.20)", noisy_input_test_mse, mse_to_psnr(noisy_input_test_mse), eval_corrupted),
        ("Corrupted -> Clean AE Recon", clean_ae_denoise_mse, mse_to_psnr(clean_ae_denoise_mse), eval_recon_clean_ae),
        ("Corrupted -> DAE Recon", dae_denoise_mse, mse_to_psnr(dae_denoise_mse), eval_recon_dae),
    ]
    for label, mse_v, psnr_v, ev in rows_b:
        psnr_s = "    inf" if math.isinf(psnr_v) else f"{psnr_v:>6.2f}dB"
        print(f"{label:<28} {mse_v:>13.6f} {psnr_s:>8} {ev['acc']*100:>11.2f}% {ev['ece']:>8.4f}")

    print("\n======================== Q3(c) SUMMARY ========================")
    print(f"{'Encoder':<10} {'Latent':>7} {'TestCleanMSE':>13} {'TestPSNR':>9} {'ProbeVal':>9} {'ProbeTest':>10} {'BestWD':>8}")
    for name, r in q3c_results.items():
        print(f"{name:<10} {r['latent_dim']:>7d} {r['test_clean_mse']:>13.6f} {r['test_clean_psnr']:>8.2f}dB "
              f"{r['probe_val_acc']*100:>8.2f}% {r['probe_test_acc']*100:>9.2f}% {r['probe_best_wd']:>8g}")
    print("Saved full logs to logs/q3_results.json and visuals to logs/q3_visual_samples.npz")


if __name__ == "__main__":
    main()
