import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional attention. Keep Attention3d.py next to this file if you want attn="ca"/"ca_max"/"se".
try:
    from Attention3d import make_attn
except ImportError:  # plain run without the attention module present
    def make_attn(kind, channels, reduction=32):
        if kind is None:
            return nn.Identity()
        raise ImportError(
            "attn=%r requested but Attention3d.py was not found next to multi_model.py" % kind
        )


def norm3d(channels):
    """InstanceNorm instead of BatchNorm.

    BatchNorm over a 3D batch of 2-4 volumes gives very noisy statistics, and at
    eval time the running estimates built from that noise are what gets used.
    InstanceNorm normalises each sample independently so train and eval behave
    the same. affine=True keeps the learnable scale/shift.
    """
    return nn.InstanceNorm3d(channels, affine=True)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, attn=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.n1 = norm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.n2 = norm3d(out_channels)

        self.attn = make_attn(attn, out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1),
                norm3d(out_channels),
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        out = self.attn(out)
        out = out + residual
        return self.relu(out)


class ContextBlock(nn.Module):
    """Parallel dilated convs at the bottleneck.

    Dilation rates are now (1, 2, 3) rather than (1, 2, 4, 8). At depth 4 the
    bottleneck of a 96x96x160 patch is only 6x6x10 voxels, so a dilation of 8
    (padding 8) would sample almost entirely from zero padding. Rates are capped
    so the kernel footprint stays inside the real feature map.
    """

    def __init__(self, in_channels, out_channels, dilations=(1, 2, 3)):
        super(ContextBlock, self).__init__()
        self.branches = nn.ModuleList(
            [
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=d,
                    dilation=d,
                )
                for d in dilations
            ]
        )

        self.fusion = nn.Sequential(
            norm3d(out_channels * len(dilations)),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels * len(dilations), out_channels, kernel_size=1),
            norm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.fusion(torch.cat([b(x) for b in self.branches], dim=1))


def _match(src, ref):
    """Trilinear resize src to ref's spatial size if they drifted apart."""
    if src.shape[2:] != ref.shape[2:]:
        src = F.interpolate(
            src, size=ref.shape[2:], mode="trilinear", align_corners=False
        )
    return src


class SpineResUNet(nn.Module):
    """4-level residual U-Net with a dilated context bottleneck.

    Every spatial dimension of the input must be divisible by 16 (4 poolings).
    96 x 96 x 160 works. So does the old 128 x 128 x 64, which lets you smoke
    test this model before repatching the dataset.
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=29,
        base_filters=16,
        attn=None,
        deep_supervision=False,
    ):
        super(SpineResUNet, self).__init__()

        f = base_filters
        self.deep_supervision = deep_supervision

        # ---------------- encoder ----------------
        self.enc1 = ResidualBlock(in_channels, f, attn)
        self.pool1 = nn.MaxPool3d(2)

        self.enc2 = ResidualBlock(f, f * 2, attn)
        self.pool2 = nn.MaxPool3d(2)

        self.enc3 = ResidualBlock(f * 2, f * 4, attn)
        self.pool3 = nn.MaxPool3d(2)

        self.enc4 = ResidualBlock(f * 4, f * 8, attn)          # new level
        self.pool4 = nn.MaxPool3d(2)                            # new level

        # ---------------- bottleneck ----------------
        self.bottleneck = ContextBlock(f * 8, f * 16)

        # ---------------- decoder ----------------
        self.up4 = nn.ConvTranspose3d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4 = ResidualBlock(f * 16, f * 8, attn)          # new level

        self.up3 = nn.ConvTranspose3d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(f * 8, f * 4, attn)

        self.up2 = nn.ConvTranspose3d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(f * 4, f * 2, attn)

        self.up1 = nn.ConvTranspose3d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(f * 2, f, attn)

        self.final = nn.Conv3d(f, out_channels, kernel_size=1)

        # Optional auxiliary heads at 1/2 and 1/4 resolution.
        # Off by default so nothing downstream changes.
        if deep_supervision:
            self.ds2 = nn.Conv3d(f * 2, out_channels, kernel_size=1)
            self.ds3 = nn.Conv3d(f * 4, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        b = self.bottleneck(p4)

        d4 = self.dec4(torch.cat([_match(self.up4(b), e4), e4], dim=1))
        d3 = self.dec3(torch.cat([_match(self.up3(d4), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([_match(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([_match(self.up1(d2), e1), e1], dim=1))

        out = self.final(d1)

        if self.deep_supervision and self.training:
            return out, self.ds2(d2), self.ds3(d3)
        return out


if __name__ == "__main__":
    for shape in ((96, 96, 160), (128, 128, 64)):
        model = SpineResUNet()
        n = sum(p.numel() for p in model.parameters())
        x = torch.randn(1, 1, *shape)
        y = model(x)
        print(f"input {tuple(x.shape)} -> output {tuple(y.shape)}   params {n:,}")