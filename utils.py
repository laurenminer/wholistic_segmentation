from pathlib import Path
import numpy as np
import tifffile


def load_frame(data_dir: Path, channel: str, frame_idx: int) -> np.ndarray:
    """Load a single frame from the specified channel."""
    path = data_dir / channel / f"frame_{frame_idx:06d}.ome.tif"
    return tifffile.imread(path).astype(np.float32)


def build_calcium_reference(data_dir: Path, n_frames: int = 800) -> np.ndarray:
    """Average all calcium frames to build a high-SNR reference for segmentation.

    The reference/ directory contains membrane channel averages, so we build
    our own calcium reference by averaging registered calcium frames directly.
    """
    print(f"Building calcium reference from {n_frames} frames...")
    acc = None
    for i in range(n_frames):
        if i % 200 == 0:
            print(f"  Frame {i}/{n_frames}...")
        f = load_frame(data_dir, "calcium", i)
        if acc is None:
            acc = f
        else:
            acc += f
    return acc / n_frames
