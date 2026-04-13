"""
src/batch_inference.py — Batch SAM 3 inference over shipping-container datasets.

Segments the frontal plane of shipping containers in every image discovered
across one or more YOLO-formatted dataset roots.

The model is loaded ONCE at startup; results are saved per-image to:
    output/<dataset_name>/<image_stem>.png

Usage
-----
    # Full run over both datasets
    python src/batch_inference.py \\
        --datasets data/ContainerDetection.yolo26 data/ContainerDetection2

    # Quick smoke test — first 5 images from one dataset
    python src/batch_inference.py \\
        --datasets data/ContainerDetection.yolo26 \\
        --max-images 5

    # Custom query / threshold
    python src/batch_inference.py \\
        --datasets data/ContainerDetection.yolo26 \\
        --query "front face of a shipping container" \\
        --threshold 0.3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path when running as a script
# ---------------------------------------------------------------------------
_SRC = Path(__file__).resolve().parent          # .../sam3/src
_ROOT = _SRC.parent                             # .../sam3
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data import ContainerImageDataset      # noqa: E402
from src.viz import show_image_and_masks        # noqa: E402

# ---------------------------------------------------------------------------
# Auth & Device
# ---------------------------------------------------------------------------

_hf_token = os.environ.get("HF_TOKEN")
if not _hf_token:
    raise EnvironmentError(
        "HF_TOKEN environment variable is not set. "
        "Copy .env.example to .env and add your token."
    )

_device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Default values (overridable via CLI)
# ---------------------------------------------------------------------------

DEFAULT_QUERY     = "frontal plane of a shipping container"
DEFAULT_THRESHOLD = 0.5
DEFAULT_BATCH     = 1


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id: str = "facebook/sam3"):
    """Load SAM 3 model and processor once; return (model, processor)."""
    from transformers import Sam3Model, Sam3Processor   # lazy import

    print(f"[batch_inference] Loading model '{model_id}' on {_device} …")
    t0 = time.perf_counter()

    processor = Sam3Processor.from_pretrained(model_id, token=_hf_token)
    model     = Sam3Model.from_pretrained(model_id, token=_hf_token).to(_device)
    model.eval()

    print(f"[batch_inference] Model ready in {time.perf_counter() - t0:.1f}s")
    return model, processor


# ---------------------------------------------------------------------------
# Single-image inference (called inside the batch loop)
# ---------------------------------------------------------------------------

def infer_single(
    model,
    processor,
    image,
    text_query: str,
    threshold: float,
) -> dict:
    """
    Run SAM 3 on one PIL image with a text query.

    Returns
    -------
    dict with keys:
        masks  : list[np.ndarray]   — binary (H, W) masks
        scores : list[float]        — confidence per mask
        boxes  : list[list[float]]  — [x1, y1, x2, y2] per mask
    """
    inputs = processor(
        images=image,
        text=text_query,
        return_tensors="pt",
    ).to(_device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=threshold,
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]

    return {
        "masks":  [m.cpu().numpy() for m in results["masks"]],
        "scores": [s.item()        for s in results["scores"]],
        "boxes":  [b.cpu().numpy().tolist() for b in results["boxes"]],
    }


# ---------------------------------------------------------------------------
# Batch loop
# ---------------------------------------------------------------------------

def run_batch(
    datasets:    list[str],
    text_query:  str        = DEFAULT_QUERY,
    batch_size:  int        = DEFAULT_BATCH,
    threshold:   float      = DEFAULT_THRESHOLD,
    max_images:  int | None = None,
    output_root: str        = "output",
    split:       str        = "train",
    save_viz:    bool       = True,
    show_viz:    bool       = False,
) -> None:
    """
    Main entry point for batch inference.

    Parameters
    ----------
    datasets    : list of dataset root paths.
    text_query  : text prompt for SAM 3.
    batch_size  : images per DataLoader batch (currently only 1 is safe for SAM3).
    threshold   : score / mask threshold for post-processing.
    max_images  : cap per dataset (None = all images).
    output_root : parent directory for saved visualisations.
    split       : YOLO split to use (default "train").
    save_viz    : persist side-by-side PNG to disk.
    show_viz    : call plt.show() (set False in headless environments).
    """
    # ---- Dataset & DataLoader ------------------------------------------------
    ds = ContainerImageDataset(
        roots=datasets,
        split=split,
        max_images=max_images,
    )

    if len(ds) == 0:
        print("[batch_inference] No images found — check --datasets paths.")
        return

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,          # PIL images can't be pickled across workers easily
        collate_fn=ContainerImageDataset.collate_fn,
    )

    # ---- Model ---------------------------------------------------------------
    model, processor = load_model()

    # ---- Counters ------------------------------------------------------------
    total        = len(ds)
    processed    = 0
    total_masks  = 0
    t_start      = time.perf_counter()

    print(f"\n[batch_inference] Starting inference over {total} image(s)")
    print(f"  query     : \"{text_query}\"")
    print(f"  threshold : {threshold}")
    print(f"  device    : {_device}")
    print(f"  output    : ./{output_root}/\n")

    # ---- Main loop -----------------------------------------------------------
    for batch_images, batch_paths in loader:
        for image, img_path_str in zip(batch_images, batch_paths):
            img_path    = Path(img_path_str)
            dataset_name = img_path.parts[-4]   # …/<root>/train/images/<file>

            processed += 1
            prefix = f"[{processed:>4}/{total}]"

            try:
                t0     = time.perf_counter()
                preds  = infer_single(model, processor, image, text_query, threshold)
                elapsed = time.perf_counter() - t0

                n_masks = len(preds["masks"])
                total_masks += n_masks
                top_score  = max(preds["scores"], default=0.0)

                print(
                    f"{prefix} {img_path.name}  →  "
                    f"{n_masks} mask(s)  top={top_score:.3f}  "
                    f"({elapsed:.2f}s)"
                )

                if save_viz:
                    out_dir  = Path(output_root) / dataset_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    save_path = str(out_dir / (img_path.stem + ".png"))
                else:
                    save_path = None

                import matplotlib
                if not show_viz:
                    matplotlib.use("Agg")   # headless backend — no display needed

                show_image_and_masks(
                    image,
                    preds["masks"],
                    preds["scores"],
                    text_query=text_query,
                    save_path=save_path,
                )

            except Exception as exc:
                print(f"{prefix} ERROR on {img_path.name}: {exc}")
                continue

    # ---- Summary -------------------------------------------------------------
    wall = time.perf_counter() - t_start
    print(
        f"\n[batch_inference] Done. "
        f"{processed} image(s) in {wall:.1f}s "
        f"({wall/max(processed,1):.2f}s/img)  |  "
        f"{total_masks} total mask(s) found."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch SAM 3 inference — segment frontal plane of shipping containers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["data/ContainerDetection.yolo26", "data/ContainerDetection2"],
        metavar="DIR",
        help="One or more YOLO dataset root directories.",
    )
    p.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Text prompt for SAM 3.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH,
        help="Images per batch (keep at 1 until SAM3 batch API is validated).",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Score/mask threshold for post-processing.",
    )
    p.add_argument(
        "--max-images",
        type=int,
        default=None,
        metavar="N",
        help="Cap images per dataset root (useful for smoke tests).",
    )
    p.add_argument(
        "--split",
        default="train",
        help="YOLO split sub-directory to use.",
    )
    p.add_argument(
        "--output",
        default="output",
        metavar="DIR",
        help="Root directory for saved visualisation PNGs.",
    )
    p.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display each result interactively (requires a display / X11).",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        default=False,
        help="Skip saving PNGs to disk.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_batch(
        datasets    = args.datasets,
        text_query  = args.query,
        batch_size  = args.batch_size,
        threshold   = args.threshold,
        max_images  = args.max_images,
        output_root = args.output,
        split       = args.split,
        save_viz    = not args.no_save,
        show_viz    = args.show,
    )
