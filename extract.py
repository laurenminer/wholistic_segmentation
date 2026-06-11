from pathlib import Path
import numpy as np
import pandas as pd

from utils import load_frame


def precompute_roi_indices(labels: np.ndarray) -> dict[int, tuple]:
    """Precompute voxel indices for each ROI label."""
    roi_ids = np.unique(labels[labels > 0])
    indices = {}
    for roi_id in roi_ids:
        indices[roi_id] = np.where(labels == roi_id)
    return indices


def extract_traces(
    data_dir: Path,
    labels: np.ndarray,
    n_frames: int = 800,
) -> pd.DataFrame:
    """Extract mean fluorescence traces for each ROI across all frames."""
    roi_indices = precompute_roi_indices(labels)
    roi_ids = sorted(roi_indices.keys())
    n_rois = len(roi_ids)

    traces = np.zeros((n_rois, n_frames), dtype=np.float32)

    for frame_idx in range(n_frames):
        if frame_idx % 100 == 0:
            print(f"  Extracting frame {frame_idx}/{n_frames}...")
        vol = load_frame(data_dir, "calcium", frame_idx)
        for i, roi_id in enumerate(roi_ids):
            traces[i, frame_idx] = vol[roi_indices[roi_id]].mean()

    return pd.DataFrame(
        traces,
        index=pd.Index(roi_ids, name="roi_id"),
        columns=[f"frame_{i:04d}" for i in range(n_frames)],
    )
