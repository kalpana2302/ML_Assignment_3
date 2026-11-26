import torch
import torch.nn as nn


class MLPPlain(nn.Module):
    """Vanilla 3-hidden-layer ReLU MLP (697,010 params)."""
    def __init__(self, in_dim: int = 3072, hidden_dim: int = 200, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MLPOpt(nn.Module):
    """Parameter-matched MLP with LayerNorm + Residual skips (698,210 params)."""
    def __init__(self, in_dim: int = 3072, hidden_dim: int = 200, num_classes: int = 10, dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(self.act(self.ln1(self.fc1(self.flatten(x)))))
        h = h + self.drop(self.act(self.ln2(self.fc2(h))))
        h = h + self.drop(self.act(self.ln3(self.fc3(h))))
        return self.head(h)


class MLPCapacity(nn.Module):
    """High-capacity MLP for Q1(b) memorization study (3,809,034 params)."""
    def __init__(self, in_dim: int = 3072, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNNClean(nn.Module):
    """Parameter-matched 6-conv CNN with GAP (693,842 params). Reused in Q2, Q3(b), and Q4."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1: 32x32
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Stage 2: 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Stage 3: 8x8
            nn.Conv2d(128, 164, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(164),
            nn.ReLU(inplace=True),
            nn.Conv2d(164, 164, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(164),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(164, num_classes)

    def extract_features(self, x):
        h = self.features(x)
        return self.gap(h).flatten(1)  # (N, 164)

    def forward(self, x):
        return self.head(self.extract_features(x))


class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder with variable 1x1 bottleneck capacity (latent_dim = 16 * bottleneck_ch)."""
    def __init__(self, bottleneck_ch: int = 32):
        super().__init__()
        self.bottleneck_ch = bottleneck_ch
        self.latent_dim = 16 * bottleneck_ch

        self.enc_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),     # 16x16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),    # 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),   # 4x4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),  # 4x4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, bottleneck_ch, kernel_size=1, stride=1, padding=0),    # 4x4 x C_bot
        )

        self.dec_conv = nn.Sequential(
            nn.Conv2d(bottleneck_ch, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),   # 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),    # 32x32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        z_map = self.enc_conv(x)
        return z_map.flatten(1)  # (N, 16 * bottleneck_ch)

    def forward(self, x):
        z_map = self.enc_conv(x)
        recon = self.dec_conv(z_map)
        return recon, z_map.flatten(1)
