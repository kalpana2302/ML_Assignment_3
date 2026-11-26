import json
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import datasets
from sklearn.model_selection import StratifiedShuffleSplit

ROLL_NUMBER = "M24MA2005"
SEED = 242005
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def prepare_splits(data_dir: str = "data", seed: int = SEED):
    """Create and persist the stratified 45k/5k split, Q4 10k subset, train stats, and Q2 permutations."""
    os.makedirs(data_dir, exist_ok=True)
    split_path = os.path.join(data_dir, "split_indices.json")
    meta_path = os.path.join(data_dir, "split_metadata.json")

    train_raw = datasets.CIFAR10(root=data_dir, train=True, download=True)
    _ = datasets.CIFAR10(root=data_dir, train=False, download=True)

    if os.path.exists(split_path) and os.path.exists(meta_path):
        with open(split_path, "r") as f:
            splits = json.load(f)
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return splits, meta

    targets = np.array(train_raw.targets)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=5000, random_state=seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(targets)), targets))
    train_idx = train_idx.tolist()
    val_idx = val_idx.tolist()

    # Fixed stratified 10,000 subset from the 45,000 train split for Q4 kernel SVMs & clustering
    train_targets = targets[train_idx]
    sss_q4 = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=seed)
    q4_rel_idx, _ = next(sss_q4.split(np.zeros(len(train_targets)), train_targets))
    q4_train_idx = [train_idx[i] for i in q4_rel_idx]

    # Compute normalization mean/std strictly on the 45,000 training images
    train_imgs = train_raw.data[train_idx].astype(np.float32) / 255.0  # (45000, 32, 32, 3)
    mean = train_imgs.mean(axis=(0, 1, 2)).tolist()
    std = train_imgs.std(axis=(0, 1, 2)).tolist()

    # Fixed spatial permutations for Q2(b) and Q2(c)
    rng = np.random.RandomState(seed)
    pixel_perm = rng.permutation(32 * 32).tolist()
    patch8_perm = rng.permutation(4 * 4).tolist()

    splits = {
        "seed": seed,
        "roll_number": ROLL_NUMBER,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "q4_train_indices": q4_train_idx,
    }
    meta = {
        "seed": seed,
        "roll_number": ROLL_NUMBER,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": 10000,
        "n_q4_train": len(q4_train_idx),
        "train_class_counts": np.bincount(targets[train_idx]).tolist(),
        "val_class_counts": np.bincount(targets[val_idx]).tolist(),
        "q4_class_counts": np.bincount(targets[q4_train_idx]).tolist(),
        "mean": mean,
        "std": std,
        "pixel_perm": pixel_perm,
        "patch8_perm": patch8_perm,
    }

    with open(split_path, "w") as f:
        json.dump(splits, f)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return splits, meta


def load_cifar10_tensors(data_dir: str = "data"):
    """Load CIFAR-10 splits into RAM as float32 tensors in [0, 1], shape (N, 3, 32, 32)."""
    splits, meta = prepare_splits(data_dir=data_dir)
    train_raw = datasets.CIFAR10(root=data_dir, train=True, download=False)
    test_raw = datasets.CIFAR10(root=data_dir, train=False, download=False)

    all_train_x = torch.from_numpy(train_raw.data).permute(0, 3, 1, 2).float() / 255.0
    all_train_y = torch.tensor(train_raw.targets, dtype=torch.long)

    train_idx = splits["train_indices"]
    val_idx = splits["val_indices"]

    train_x, train_y = all_train_x[train_idx], all_train_y[train_idx]
    val_x, val_y = all_train_x[val_idx], all_train_y[val_idx]

    test_x = torch.from_numpy(test_raw.data).permute(0, 3, 1, 2).float() / 255.0
    test_y = torch.tensor(test_raw.targets, dtype=torch.long)

    return train_x, train_y, val_x, val_y, test_x, test_y, splits, meta


def apply_pixel_perm(x: torch.Tensor, perm: list) -> torch.Tensor:
    """Permute the 32x32=1024 spatial locations while keeping RGB values intact per pixel."""
    N, C, H, W = x.shape
    perm_t = torch.tensor(perm, dtype=torch.long, device=x.device)
    flat = x.reshape(N, C, H * W)
    return flat[:, :, perm_t].reshape(N, C, H, W)


def apply_patch_perm(x: torch.Tensor, patch_perm: list, patch_size: int = 8) -> torch.Tensor:
    """Divide (N, C, 32, 32) into 4x4 grid of 8x8 patches and apply a fixed permutation."""
    N, C, H, W = x.shape
    gh, gw = H // patch_size, W // patch_size
    perm_t = torch.tensor(patch_perm, dtype=torch.long, device=x.device)
    patches = x.reshape(N, C, gh, patch_size, gw, patch_size)
    patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(N, gh * gw, C, patch_size, patch_size)
    patches = patches[:, perm_t]
    out = patches.reshape(N, gh, gw, C, patch_size, patch_size).permute(0, 3, 1, 4, 2, 5)
    return out.reshape(N, C, H, W)


class CIFAR10TensorDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, mean=None, std=None, augment: bool = False):
        self.x = x
        self.y = y
        self.augment = augment
        if mean is not None and std is not None:
            self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        else:
            self.mean = None
            self.std = None

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        img = self.x[idx]
        if self.mean is not None:
            img = (img - self.mean) / self.std
        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            img = F.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
            top = torch.randint(0, 9, (1,)).item()
            left = torch.randint(0, 9, (1,)).item()
            img = img[:, top:top + 32, left:left + 32]
        return img, self.y[idx]


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15):
    """Compute Expected Calibration Error (ECE) and per-bin calibration stats."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (count / len(targets)) * abs(avg_acc - avg_conf)
            bin_stats.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": count,
                              "avg_conf": avg_conf, "avg_acc": avg_acc})
        else:
            bin_stats.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": 0,
                              "avg_conf": None, "avg_acc": None})
    return float(ece), bin_stats
