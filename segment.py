from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from skimage.measure import regionprops

from utils import build_calcium_reference


def build_segmentation_reference(data_dir: Path, smooth_sigma: float = 1.5) -> np.ndarray:
    """Build a smoothed high-SNR calcium reference volume for segmentation."""
    ref = build_calcium_reference(data_dir)
    print(f"Reference shape: {ref.shape}, range: [{ref.min():.2f}, {ref.max():.2f}]")
    return gaussian_filter(ref, sigma=smooth_sigma)


def detect_nuclei(
    reference: np.ndarray,
    dog_sigma_small: float = 2.0,
    dog_sigma_large: float = 6.0,
    min_distance: int = 4,
    threshold_rel: float = 0.07,
) -> np.ndarray:
    """Detect nuclear centers using Difference-of-Gaussians + peak finding."""
    dog = gaussian_filter(reference, sigma=dog_sigma_small) - gaussian_filter(reference, sigma=dog_sigma_large)
    seeds = peak_local_max(dog, min_distance=min_distance, threshold_rel=threshold_rel)
    print(f"Detected {len(seeds)} nuclei")
    return seeds


def segment_rois(
    reference: np.ndarray,
    seeds: np.ndarray,
    radius: int = 3,
) -> np.ndarray:
    """Create spherical ROIs centered on each detected nucleus.

    Uses fixed-radius spheres rather than watershed, which is more robust
    for nuclear-localized sensors where nuclei are roughly spherical.
    Overlapping voxels are assigned to the first (brightest) seed.
    """
    shape = reference.shape
    labels = np.zeros(shape, dtype=np.int32)

    # Sort seeds by intensity (brightest first) so brighter nuclei get priority
    seed_intensities = reference[seeds[:, 0], seeds[:, 1], seeds[:, 2]]
    order = np.argsort(seed_intensities)[::-1]
    seeds = seeds[order]

    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    for i, (sz, sy, sx) in enumerate(seeds, start=1):
        dist_sq = (zz - sz) ** 2 + (yy - sy) ** 2 + (xx - sx) ** 2
        sphere = dist_sq <= radius ** 2
        mask = sphere & (labels == 0)
        labels[mask] = i

    n_rois = len(np.unique(labels[labels > 0]))
    print(f"Created {n_rois} spherical ROIs (radius={radius})")
    return labels


def compute_roi_metadata(labels: np.ndarray) -> pd.DataFrame:
    """Compute centroid and volume for each ROI."""
    props = regionprops(labels)
    rows = []
    for p in props:
        z, y, x = p.centroid
        rows.append({
            "roi_id": p.label,
            "z": round(z, 1),
            "y": round(y, 1),
            "x": round(x, 1),
            "volume_voxels": p.area,
        })
    return pd.DataFrame(rows)
