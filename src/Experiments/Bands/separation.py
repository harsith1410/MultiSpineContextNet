"""
separation.py
-------------
Turning a 3-class probability volume (background / vertebra / band) into
instances, without retraining anything.

The band segmenter produces a good band on average (Dice ~0.73) but the
average hides holes. One hole at one interface merges two vertebrae and
costs you both. Taking the argmax is the most fragile way to read the
band, because it only cuts where P(band) beats both other classes, so an
interface where the band reached 0.35 and lost is left wide open.

Three readings, cheapest first:

  "argmax"     what instance_eval does today. The baseline.
  "thresh"     cut wherever P(band) > t, for t well below 0.5. Closes
               holes that argmax loses by a nose.
  "watershed"  flood from confident vertebra interiors, using P(band) as
               the elevation map. Basins meet at the ridge of band
               probability whether or not that ridge ever crosses a
               threshold, so holes stop mattering.

All three take (3, D, H, W) softmax probabilities and return an int32
label volume, 0 for background.

Run this file directly for the self tests.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

try:
    from skimage.segmentation import watershed as _watershed
    HAVE_SKIMAGE = True
except ImportError:                                    # pragma: no cover
    HAVE_SKIMAGE = False

BG, VERT, BAND = 0, 1, 2

# Defaults. The sweep below is there precisely because these are guesses.
BAND_THRESH = 0.30     # for "thresh": cut where P(band) exceeds this
SEED_THRESH = 0.60     # for "watershed": a seed voxel needs this much P(vertebra)
SEED_BAND_MAX = 0.20   # and this little P(band)
SEED_ERODE = 1         # erosions applied to the seed mask
MIN_SIZE = 200         # components below this many voxels are discarded


# ---------------------------------------------------------------- helpers

def _foreground(probs: np.ndarray) -> np.ndarray:
    """Anything the network did not call background."""
    return probs[BG] < 0.5


def _drop_small(lab: np.ndarray, min_size: int) -> np.ndarray:
    """Zero out components below min_size and renumber the survivors."""
    if lab.max() == 0:
        return lab
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    keep = np.flatnonzero(counts >= min_size)
    if keep.size == 0:
        return np.zeros_like(lab)
    remap = np.zeros(counts.size, dtype=np.int32)
    remap[keep] = np.arange(1, keep.size + 1, dtype=np.int32)
    return remap[lab]


def _give_back(lab: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """
    Hand every foreground voxel that is not yet in a component to its
    nearest component. This is what reclaims the band voxels themselves
    after they have been used to cut.
    """
    if lab.max() == 0:
        return lab
    empty = lab == 0
    if not empty.any():
        return lab
    _, idx = ndi.distance_transform_edt(empty, return_indices=True)
    filled = lab[tuple(idx)]
    return np.where(fg, filled, 0).astype(np.int32)


# ------------------------------------------------------------ the readings

def _from_core(core: np.ndarray, fg: np.ndarray, min_size: int) -> np.ndarray:
    """Connected components on a cut mask, then give the cut voxels back."""
    lab, _ = ndi.label(core)
    lab = _drop_small(lab.astype(np.int32), min_size)
    return _give_back(lab, fg)


def instances_from_probs(
    probs: np.ndarray,
    mode: str = "watershed",
    band_thresh: float = BAND_THRESH,
    seed_thresh: float = SEED_THRESH,
    seed_band_max: float = SEED_BAND_MAX,
    seed_erode: int = SEED_ERODE,
    min_size: int = MIN_SIZE,
) -> np.ndarray:
    """
    probs : (3, D, H, W) float, softmax over [background, vertebra, band]
    mode  : "argmax" | "thresh" | "watershed"
    returns int32 labels, 0 = background
    """
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim != 4 or probs.shape[0] != 3:
        raise ValueError(f"expected (3, D, H, W), got {probs.shape}")

    fg = _foreground(probs)
    if not fg.any():
        return np.zeros(probs.shape[1:], dtype=np.int32)

    vert, band = probs[VERT], probs[BAND]

    if mode == "argmax":
        return _from_core(fg & (vert >= band), fg, min_size)

    if mode == "thresh":
        return _from_core(fg & (band <= band_thresh), fg, min_size)

    if mode == "watershed":
        if not HAVE_SKIMAGE:
            raise RuntimeError("watershed needs scikit-image: pip install scikit-image")
        seeds = fg & (vert >= seed_thresh) & (band <= seed_band_max)
        for _ in range(int(seed_erode)):
            seeds = ndi.binary_erosion(seeds)
        markers, _ = ndi.label(seeds)
        markers = _drop_small(markers.astype(np.int32), max(min_size // 4, 1))
        if markers.max() == 0:
            # No confident interiors anywhere. Fall back rather than return nothing.
            return _from_core(fg & (band <= band_thresh), fg, min_size)
        lab = _watershed(band, markers, mask=fg).astype(np.int32)
        return _drop_small(lab, min_size)

    raise ValueError(f"unknown mode {mode!r}")


# ------------------------------------------------------------------ sweep

def sweep_grid(include_watershed: bool = True) -> list[dict]:
    """The settings worth trying, cheapest first."""
    grid = [{"mode": "argmax"}]
    for t in (0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15):
        grid.append({"mode": "thresh", "band_thresh": t})
    if include_watershed and HAVE_SKIMAGE:
        for st in (0.50, 0.60, 0.70):
            for er in (0, 1, 2):
                grid.append({"mode": "watershed", "seed_thresh": st, "seed_erode": er})
    return grid


def describe(cfg: dict) -> str:
    if cfg["mode"] == "argmax":
        return "argmax"
    if cfg["mode"] == "thresh":
        return f"thresh t={cfg['band_thresh']:.2f}"
    return f"watershed seed={cfg.get('seed_thresh', SEED_THRESH):.2f} erode={cfg.get('seed_erode', SEED_ERODE)}"


# ------------------------------------------------------------- self tests

def _two_blocks_with_a_hole(hole: bool = True):
    """
    Two 20x20x20 vertebrae stacked along axis 0 with a 3-voxel band between
    them. When hole=True the band probability collapses over a small patch
    of the interface, which is exactly the failure that merges vertebrae.
    """
    D, H, W = 48, 24, 24
    p = np.zeros((3, D, H, W), dtype=np.float32)
    p[BG] = 1.0

    fg = np.zeros((D, H, W), dtype=bool)
    fg[2:22, 2:22, 2:22] = True        # lower vertebra
    fg[25:45, 2:22, 2:22] = True       # upper vertebra
    fg[22:25, 2:22, 2:22] = True       # the band region between them

    band = np.zeros((D, H, W), dtype=np.float32)
    band[22:25, 2:22, 2:22] = 0.80
    if hole:
        band[22:25, 8:14, 8:14] = 0.35  # loses the argmax, keeps a ridge

    p[BG][fg] = 0.0
    p[BAND] = band * fg
    p[VERT] = np.where(fg, 1.0 - band, 0.0)
    return p


def self_test() -> None:
    ok = 0

    # 1. a clean band splits under every reading
    p = _two_blocks_with_a_hole(hole=False)
    for mode in ("argmax", "thresh", "watershed"):
        lab = instances_from_probs(p, mode=mode, min_size=100)
        n = len(np.unique(lab)) - 1
        assert n == 2, f"{mode} on a clean band gave {n} instances, expected 2"
    print("  ok  clean band splits under argmax, thresh and watershed")
    ok += 1

    # 2. a hole in the band merges under argmax
    p = _two_blocks_with_a_hole(hole=True)
    lab = instances_from_probs(p, mode="argmax", min_size=100)
    n = len(np.unique(lab)) - 1
    assert n == 1, f"argmax on a holed band gave {n}, expected the merge (1)"
    print("  ok  a hole in the band merges under argmax, as observed on AWS")
    ok += 1

    # 3. the threshold reading recovers it
    lab = instances_from_probs(p, mode="thresh", band_thresh=0.30, min_size=100)
    n = len(np.unique(lab)) - 1
    assert n == 2, f"thresh t=0.30 gave {n} instances, expected 2"
    print("  ok  thresh t=0.30 recovers the split")
    ok += 1

    # 4. watershed recovers it too, without needing a threshold at all
    lab = instances_from_probs(p, mode="watershed", min_size=100)
    n = len(np.unique(lab)) - 1
    assert n == 2, f"watershed gave {n} instances, expected 2"
    print("  ok  watershed recovers the split with no threshold tuning")
    ok += 1

    # 5. every foreground voxel ends up owned, band voxels included
    lab = instances_from_probs(p, mode="watershed", min_size=100)
    fg = _foreground(p)
    assert (lab[fg] > 0).all(), "some foreground voxels were left unassigned"
    assert (lab[~fg] == 0).all(), "labels leaked outside the foreground"
    print("  ok  foreground fully owned, nothing leaks outside it")
    ok += 1

    # 6. small specks are discarded
    p2 = _two_blocks_with_a_hole(hole=False)
    p2[BG][40, 1, 1] = 0.0
    p2[VERT][40, 1, 1] = 1.0
    lab = instances_from_probs(p2, mode="argmax", min_size=100)
    assert len(np.unique(lab)) - 1 == 2, "a single-voxel speck survived min_size"
    print("  ok  specks below min_size are discarded")
    ok += 1

    # 7. an empty volume is handled rather than crashing
    empty = np.zeros((3, 8, 8, 8), dtype=np.float32)
    empty[BG] = 1.0
    lab = instances_from_probs(empty, mode="watershed")
    assert lab.max() == 0 and lab.shape == (8, 8, 8)
    print("  ok  an all-background volume returns no instances")
    ok += 1

    print(f"\n{ok}/7 passed")


if __name__ == "__main__":
    print(f"scikit-image available: {HAVE_SKIMAGE}\n")
    self_test()
