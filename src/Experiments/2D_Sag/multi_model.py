"""2D sagittal U-Net for single-stage 29-class vertebra segmentation.

FOUR POOLINGS, WITH THE REACH PUT BACK BY ANISOTROPIC DILATION.

The one thing this architecture must do is let a pixel at L5 see C1. Naming
without an instance step works only by counting down the column, so a network
whose receptive field covers half a spine will confidently label a lumbar
vertebra as thoracic, which is exactly the failure that cost the 3D pipeline
its score.

Plain pooling depth buys that reach expensively:

    pools   receptive field
      3         89 px
      4        153 px      <- short; p99 spine is 636 mm
      5        377 px      <- still short
      6        761 px      <- covers it, but bottleneck is 4 x 11

Six poolings reach far enough but crush the bottleneck to 4 x 11 cells for a
(256, 704) canvas, and three quarters of the parameters end up in levels that
see almost no spatial detail. Note these figures count the bottleneck as ONE
conv on the straight path, not two doubled over encoder and decoder; counting
it the latter way overstates every row by roughly a third.

Four poolings leave a 16 x 44 bottleneck. The canvas is (PA, IS): 16 cells
across the front-to-back axis, 44 along head-to-foot. Only the IS axis needs
long-range reach, because that is the axis vertebrae are counted along, and it
is also the axis with room to dilate. So the ContextBlock dilates ONLY on IS:

    IS dilation   footprint      IS receptive field
        1          3/44 cells        153 mm
       10         21/44              441 mm
       16         33/44              633 mm
       20         41/44              761 mm   <- covers max spine of 703 mm

PA needs far less, 223 mm at p99, and has only 16 bottleneck cells, so its
dilations stay small: 4 reaches 249 mm on a 9/16 footprint.

So the default dilations are ((1, 1), (2, 5), (3, 10), (4, 20)), each a
(PA, IS) pair. This keeps four times the bottleneck detail of a six-pooling
network, cuts parameters to a third, and still spans the whole column.

CHANNELS ARE CAPPED AT 256. Levels at the deep end hold most of the parameters
because their convs are widest while their feature maps are smallest. Capping
costs nothing in receptive field, which is set by pooling depth and dilation
alone, and nothing in activation memory, which the full-resolution early levels
dominate. It buys capacity control, which is what matters on 107 spines of
highly correlated slices.
"""

import torch
import torch.nn as nn

MAX_FILTERS = 256
POOLS = 4

# (PA, IS) per branch. PA is never dilated: that axis has only 16 bottleneck
# cells and only ~200 mm of anatomy, so it needs no reach and has no room.
DILATIONS = ((1, 1), (2, 5), (3, 10), (4, 20))


def norm2d(channels):
    # InstanceNorm, matching the 3D model. Batch statistics are useless here:
    # a batch mixes lateral slices that are nearly all background with midline
    # slices that are half vertebra.
    return nn.InstanceNorm2d(channels, affine=True)


class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = norm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = norm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                          norm2d(out_channels))
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        idt = self.skip(x)
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.relu(y + idt)


class ContextBlock(nn.Module):
    """Parallel dilated convs at the bottleneck, dilated on IS only.

    Each entry of `dilations` is a (PA, IS) pair. Padding matches per axis, so
    every branch returns the bottleneck's own size and they concatenate.
    """

    def __init__(self, in_channels, out_channels, dilations=DILATIONS):
        super(ContextBlock, self).__init__()
        self.dilations = tuple(tuple(d) for d in dilations)
        self.branches = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channels, kernel_size=3,
                       padding=(d[0], d[1]), dilation=(d[0], d[1]))
             for d in self.dilations]
        )
        n = len(self.branches)
        self.fusion = nn.Sequential(
            norm2d(out_channels * n),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * n, out_channels, kernel_size=1),
            norm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.fusion(torch.cat([b(x) for b in self.branches], dim=1))


def _match(src, ref):
    """Centre-crop or pad src to ref's spatial size.

    A canvas whose side is not a clean multiple of 2**pools comes back from the
    decoder a pixel or two off. Cropping here rather than asserting means an odd
    canvas degrades gracefully instead of crashing deep in a training run.
    """
    if src.shape[-2:] == ref.shape[-2:]:
        return src
    out = src
    for dim in (-2, -1):
        d = ref.shape[dim] - out.shape[dim]
        if d < 0:
            start = (-d) // 2
            out = out.narrow(dim, start, ref.shape[dim])
        elif d > 0:
            pad = [0, 0, 0, 0]
            idx = 0 if dim == -1 else 2
            pad[idx] = d // 2
            pad[idx + 1] = d - d // 2
            out = nn.functional.pad(out, pad)
    return out


class SagResUNet(nn.Module):

    def __init__(self, in_channels=5, out_channels=29, base_filters=32,
                 deep_supervision=False, max_filters=MAX_FILTERS,
                 pools=POOLS, dilations=DILATIONS):
        super(SagResUNet, self).__init__()
        self.deep_supervision = deep_supervision
        self.pools = pools

        f = [min(base_filters * (2 ** i), max_filters) for i in range(pools + 1)]
        self.filters = f

        self.encoders = nn.ModuleList()
        self.pools_ = nn.ModuleList()
        prev = in_channels
        for i in range(pools):
            self.encoders.append(ResidualBlock(prev, f[i]))
            self.pools_.append(nn.MaxPool2d(2))
            prev = f[i]

        self.bottleneck = ContextBlock(f[pools - 1], f[pools], dilations)

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in reversed(range(pools)):
            src = f[i + 1] if i + 1 <= pools else f[pools]
            self.ups.append(nn.ConvTranspose2d(src, f[i], kernel_size=2, stride=2))
            self.decoders.append(ResidualBlock(f[i] * 2, f[i]))

        self.final = nn.Conv2d(f[0], out_channels, kernel_size=1)

        # Auxiliary heads at the 1/2 and 1/4 decoder levels. Inert outside
        # training; DeepSupervisionLoss weights them 0.5 and 0.25.
        # Needs pools >= 3: the heads hang off feats[-2] and feats[-3], so
        # with two decoder levels feats[-3] is an IndexError at the first
        # forward pass rather than a clean failure at construction.
        self.ds_heads = None
        if deep_supervision and pools >= 3:
            self.ds_heads = nn.ModuleList(
                [nn.Conv2d(f[1], out_channels, 1), nn.Conv2d(f[2], out_channels, 1)]
            )

    def forward(self, x):
        skips = []
        for enc, pool in zip(self.encoders, self.pools_):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        feats = []
        for i, (up, dec) in enumerate(zip(self.ups, self.decoders)):
            skip = skips[self.pools - 1 - i]
            x = dec(torch.cat([_match(up(x), skip), skip], dim=1))
            feats.append(x)

        out = self.final(x)

        if self.ds_heads is not None and self.training:
            # feats runs deepest first, so the 1/4 and 1/2 levels are the last
            # two before full resolution.
            return out, self.ds_heads[0](feats[-2]), self.ds_heads[1](feats[-3])
        return out


def receptive_field(pools=POOLS, dilations=DILATIONS, convs_per_level=2, k=3):
    """Receptive field in input pixels, per axis, as (PA, IS).

    A conv of kernel k and dilation d at stride s adds (k-1)*d*s. Encoder and
    decoder are symmetric, so each level counts twice; the bottleneck counts
    once and takes its widest branch per axis.
    """
    rf = [1, 1]
    for lvl in range(pools):
        for a in (0, 1):
            rf[a] += 2 * convs_per_level * (k - 1) * (2 ** lvl)
    s = 2 ** pools
    for a in (0, 1):
        widest = max(d[a] for d in dilations)
        rf[a] += (k - 1) * widest * s
    return tuple(rf)


if __name__ == "__main__":
    CANVAS = (256, 704)

    print(f"canvas {CANVAS} (PA, IS) at 1 mm, {POOLS} poolings\n")

    bn = (CANVAS[0] >> POOLS, CANVAS[1] >> POOLS)
    print(f"bottleneck feature map: {bn[0]} x {bn[1]} cells")
    for d in DILATIONS:
        print(f"  dilation {d}: footprint {1 + 2 * d[0]}/{bn[0]} PA, "
              f"{1 + 2 * d[1]}/{bn[1]} IS")

    pa, is_ = receptive_field()
    print(f"\nreceptive field: {pa} mm PA, {is_} mm IS")
    print(f"  spine needs ~223 mm PA (p99) and 636 mm IS (p99), 703 mm max")
    print(f"  PA {'OK' if pa >= 223 else 'SHORT'}, IS {'OK' if is_ >= 703 else 'SHORT'}")

    no_dil = receptive_field(dilations=((1, 1),))
    print(f"  without dilation it would be {no_dil[0]} / {no_dil[1]} mm")

    print()
    for bf in (16, 24, 32, 48):
        m = SagResUNet(5, 29, base_filters=bf)
        n = sum(p.numel() for p in m.parameters())
        print(f"base_filters {bf:>3}  channels {str(m.filters):28s} params {n:,}")

    print()
    model = SagResUNet(5, 29, base_filters=32, deep_supervision=True)
    model.train()
    for shape in ((1, 5, 256, 704), (1, 5, 96, 256)):
        x = torch.randn(*shape)
        y = model(x)
        ds = y if isinstance(y, tuple) else (y,)
        print(f"input {tuple(x.shape)} -> {tuple(ds[0].shape)}, "
              f"deep supervision returns {len(ds)} heads "
              f"{[tuple(t.shape[2:]) for t in ds]}")

    model.eval()
    with torch.no_grad():
        y = model(torch.randn(1, 5, 256, 704))
    print(f"eval mode returns a single tensor: {tuple(y.shape)}")