# wholistic_segmentation

Neuron segmentation and trace extraction for whole-brain imaging — the **segmentation stage**
of the wholistic pipeline (`wholistic_preprocessing` → `wholistic_reg` → **segmentation** →
trace extraction).

## Pipeline
1. **`utils.py`** — I/O helpers: `load_frame` (load a channel/frame from a data dir) and
   `build_calcium_reference` (averaged calcium reference over N frames).
2. **`segment.py`** — `build_segmentation_reference` (smoothed reference volume) and
   `detect_nuclei` (locate neuron ROIs → label image).
3. **`extract.py`** — `precompute_roi_indices` (per-label voxel indices) and `extract_traces`
   (pull per-ROI calcium traces over time).
4. **`main.py`** — driver that runs the above and writes a QC figure (`generate_qc_figure`).

Outputs (ROI labels, traces, QC images) are written to `results/` (gitignored).

## Requirements
Python ≥ 3.13; `numpy`, `tifffile`, `scikit-image`, `scipy`, `pandas`, `matplotlib`
(see `pyproject.toml`). Managed with `uv`.
