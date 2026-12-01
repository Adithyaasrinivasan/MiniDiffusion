"""Time-conditioned U-Net for 28x28 grayscale images."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        angles = t.float()[:, None] * frequencies[None, :]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))

class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.time = nn.Linear(time_dim, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(F.silu(t))[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        if base < 8 or base % 8: raise ValueError('base must be a positive multiple of 8')
        d = base * 4
        self.time = TimeEmbedding(d)
        self.enc1 = ResidualBlock(1, base, d)
        self.down1 = nn.Conv2d(base, base, 4, 2, 1)
        self.enc2 = ResidualBlock(base, base*2, d)
        self.down2 = nn.Conv2d(base*2, base*2, 4, 2, 1)
        self.mid1 = ResidualBlock(base*2, base*4, d)
        self.mid2 = ResidualBlock(base*4, base*4, d)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 4, 2, 1)
        self.dec2 = ResidualBlock(base*4, base*2, d)
        self.up1 = nn.ConvTranspose2d(base*2, base, 4, 2, 1)
        self.dec1 = ResidualBlock(base*2, base, d)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x, t):
        e = self.time(t)
        a = self.enc1(x, e)                       # 28x28
        b = self.enc2(self.down1(a), e)            # 14x14
        h = self.mid2(self.mid1(self.down2(b), e), e) # 7x7
        h = self.dec2(torch.cat([self.up2(h), b], 1), e)
        h = self.dec1(torch.cat([self.up1(h), a], 1), e)
        return self.out(h)
