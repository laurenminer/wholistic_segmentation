from pathlib import Path
import numpy as np
import tifffile
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries

from segment import build_segmentation_reference, detect_nuclei, segment_rois, compute_roi_metadata
from extract import extract_traces


def generate_qc_figure(reference: np.ndarray, labels: np.ndarray, metadata, output_path: Path):
    """Generate max-intensity projection QC figure with ROI overlays."""
    ref_mip = reference.max(axis=0)
    label_mip = labels.max(axis=0)
    boundaries = find_boundaries(label_mip, mode="outer")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: reference MIP
    axes[0].imshow(ref_mip, cmap="gray")
    axes[0].set_title("Calcium reference MIP (Z)")
    axes[0].axis("off")

    # Right: reference MIP with ROI boundaries
    axes[1].imshow(ref_mip, cmap="gray")
    overlay = np.zeros((*ref_mip.shape, 4))
    overlay[boundaries] = [1, 0, 0, 0.8]
    axes[1].imshow(overlay)

    for _, row in metadata.iterrows():
        axes[1].text(
            row["x"], row["y"],
            str(int(row["roi_id"])),
            color="cyan", fontsize=4, ha="center", va="center",
        )
    axes[1].set_title(f"ROI boundaries ({len(metadata)} ROIs)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"QC figure saved to {output_path}")


def main():
    data_dir = Path("/home/lauren/wholistic_reg/ProcessedData/2026-02-26-04")
    output_dir = Path("/home/lauren/wholistic_segmentation/results/2026-02-26-04")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Build high-SNR calcium reference (averages all 800 frames)
    print("=== Building calcium reference ===")
    reference = build_segmentation_reference(data_dir)

    # Step 2: Detect nuclei
    print("=== Detecting nuclei ===")
    seeds = detect_nuclei(reference)

    # Step 3: Spherical ROIs
    print("=== Segmenting ROIs ===")
    labels = segment_rois(reference, seeds)

    # Step 4: Save labels and metadata
    tifffile.imwrite(output_dir / "roi_labels.tif", labels.astype(np.int16))
    roi_meta = compute_roi_metadata(labels)
    roi_meta.to_csv(output_dir / "roi_metadata.csv", index=False)
    print(f"Saved ROI labels and metadata ({len(roi_meta)} ROIs)")

    # Step 5: QC visualization
    print("=== Generating QC figure ===")
    generate_qc_figure(reference, labels, roi_meta, output_dir / "segmentation_qc.png")

    # Step 6: Extract traces
    print("=== Extracting traces ===")
    traces = extract_traces(data_dir, labels)
    traces.to_csv(output_dir / "traces.csv")

    print(f"=== Done! {len(roi_meta)} ROIs x {traces.shape[1]} frames ===")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
