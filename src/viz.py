"""
viz.py — Shared visualization helpers for SAM 3 segmentation results.

Kept separate from hf_inference.py so that any script can import these
utilities without triggering top-level side-effects (e.g. HF_TOKEN checks
or model loading) in other modules.
"""

from __future__ import annotations

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Colour palette — up to 10 visually distinct RGBA colours
# ---------------------------------------------------------------------------

_PALETTE = [
    [255, 56,  56,  160],   # red
    [56,  255, 56,  160],   # green
    [56,  56,  255, 160],   # blue
    [255, 200, 0,   160],   # yellow
    [0,   220, 220, 160],   # cyan
    [220, 0,   220, 160],   # magenta
    [255, 140, 0,   160],   # orange
    [128, 0,   128, 160],   # purple
    [0,   128, 128, 160],   # teal
    [255, 20,  147, 160],   # deep pink
]


def _rgba(idx: int) -> np.ndarray:
    """Return a normalised (0–1) RGBA array for palette index *idx*."""
    return np.array(_PALETTE[idx % len(_PALETTE)], dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def show_image(image: Image.Image, title: str = "Input Image") -> None:
    """Display a PIL Image using matplotlib."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_masks(
    image: Image.Image,
    masks: list,
    scores: list,
    boxes: list | None = None,
    title: str = "Segmentation Masks",
    save_path: str | None = None,
) -> None:
    """
    Overlay all predicted masks (and optionally bounding boxes) on *image*.

    Parameters
    ----------
    image     : PIL.Image.Image
    masks     : list of np.ndarray (H, W) bool/uint8 — one per detected object.
    scores    : list of float — confidence score per mask.
    boxes     : list of [x1, y1, x2, y2] or None — draws boxes when provided.
    title     : str — plot title.
    save_path : str or None — saves the figure here when given.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)

    legend_handles = []
    for idx, (mask, score) in enumerate(zip(masks, scores)):
        colour = _rgba(idx)

        mask_np = np.array(mask, dtype=bool)
        h, w = mask_np.shape
        mask_rgba = np.zeros((h, w, 4), dtype=np.float32)
        mask_rgba[mask_np] = colour
        ax.imshow(mask_rgba)
        ax.contour(mask_np, levels=[0.5], colors=[colour[:3].tolist()], linewidths=1.5)

        if boxes is not None:
            x1, y1, x2, y2 = boxes[idx]
            rect = mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2,
                edgecolor=colour[:3].tolist(),
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1, y1 - 6,
                f"#{idx + 1}  {score:.2f}",
                color="white",
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor=colour[:3].tolist(), alpha=0.7, pad=2, edgecolor="none"),
            )

        legend_handles.append(
            mpatches.Patch(facecolor=colour, label=f"Mask {idx + 1} — score: {score:.2f}")
        )

    ax.legend(handles=legend_handles, loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    _save_and_show(fig, save_path)


def show_image_and_masks(
    image: Image.Image,
    masks: list,
    scores: list,
    text_query: str = "",
    save_path: str | None = None,
) -> None:
    """
    Side-by-side view: original image on the left, masked result on the right.

    Parameters
    ----------
    image      : PIL.Image.Image
    masks      : list of np.ndarray (H, W)
    scores     : list of float
    text_query : str — the text prompt used (shown in the super-title).
    save_path  : str or None — saves the figure here when given.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(
        f'SAM 3  |  query: "{text_query}"  |  {len(masks)} object(s) found',
        fontsize=14,
        fontweight="bold",
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].set_title("Predicted Masks", fontsize=12)
    axes[1].axis("off")

    legend_handles = []
    for idx, (mask, score) in enumerate(zip(masks, scores)):
        colour = _rgba(idx)
        mask_np = np.array(mask, dtype=bool)
        h, w = mask_np.shape
        mask_rgba = np.zeros((h, w, 4), dtype=np.float32)
        mask_rgba[mask_np] = colour
        axes[1].imshow(mask_rgba)
        axes[1].contour(mask_np, levels=[0.5], colors=[colour[:3].tolist()], linewidths=1.5)
        legend_handles.append(
            mpatches.Patch(facecolor=colour, label=f"Mask {idx + 1}  ({score:.2f})")
        )

    axes[1].legend(handles=legend_handles, loc="upper right", fontsize=9, framealpha=0.8)
    plt.tight_layout()

    _save_and_show(fig, save_path)


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _save_and_show(fig: plt.Figure, save_path: str | None) -> None:
    """Save *fig* to *save_path* (creating parent dirs) then call plt.show()."""
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved → {save_path}")
    plt.show()
