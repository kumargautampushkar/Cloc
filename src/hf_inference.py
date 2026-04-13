import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import requests
import torch
from transformers import Sam3Processor, Sam3Model

# ---------------------------------------------------------------------------
# Auth & Device
# ---------------------------------------------------------------------------

hf_token = os.environ.get("HF_TOKEN")
if not hf_token:
    raise EnvironmentError(
        "HF_TOKEN environment variable is not set. "
        "Copy .env.example to .env and add your token."
    )

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

# A palette of visually distinct RGBA colours for up to 10 masks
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
    """Return a normalised (0-1) RGBA array for palette index `idx`."""
    return np.array(_PALETTE[idx % len(_PALETTE)], dtype=np.float32) / 255.0


def show_image(image: Image.Image, title: str = "Input Image") -> None:
    """
    Display a PIL Image using matplotlib.

    Parameters
    ----------
    image : PIL.Image.Image
        The image to display.
    title : str
        Title shown above the plot.
    """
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
    Overlay all predicted masks (and optionally bounding boxes) on the image.

    Parameters
    ----------
    image      : PIL.Image.Image  — the original input image.
    masks      : list of np.ndarray (H, W) bool/uint8 — one mask per object.
    scores     : list of float — confidence score for each mask.
    boxes      : list of [x1, y1, x2, y2] or None — if provided, draws boxes too.
    title      : str — plot title.
    save_path  : str or None — if given, saves the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)

    legend_handles = []

    for idx, (mask, score) in enumerate(zip(masks, scores)):
        colour = _rgba(idx)

        # --- Draw the filled mask overlay ---
        mask_np = np.array(mask, dtype=bool)
        h, w = mask_np.shape
        mask_rgba = np.zeros((h, w, 4), dtype=np.float32)
        mask_rgba[mask_np] = colour
        ax.imshow(mask_rgba)

        # --- Draw mask contour for crispness ---
        ax.contour(mask_np, levels=[0.5], colors=[colour[:3]], linewidths=1.5)

        # --- Draw bounding box if provided ---
        if boxes is not None:
            x1, y1, x2, y2 = boxes[idx]
            rect = mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2,
                edgecolor=colour[:3],
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1, y1 - 6,
                f"#{idx + 1}  {score:.2f}",
                color="white",
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor=colour[:3], alpha=0.7, pad=2, edgecolor="none"),
            )

        legend_handles.append(
            mpatches.Patch(
                facecolor=colour,
                label=f"Mask {idx + 1} — score: {score:.2f}",
            )
        )

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=9,
        framealpha=0.8,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved → {save_path}")

    plt.show()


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
    image      : PIL.Image.Image — the original input image.
    masks      : list of np.ndarray (H, W) — predicted binary masks.
    scores     : list of float — confidence scores.
    text_query : str — the text prompt used, shown in the title.
    save_path  : str or None — if given, saves the figure to this path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(
        f'SAM 3  |  query: "{text_query}"  |  {len(masks)} object(s) found',
        fontsize=14,
        fontweight="bold",
    )

    # Left — original
    axes[0].imshow(image)
    axes[0].set_title("Original Image", fontsize=12)
    axes[0].axis("off")

    # Right — overlaid masks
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
        axes[1].contour(mask_np, levels=[0.5], colors=[colour[:3]], linewidths=1.5)
        legend_handles.append(
            mpatches.Patch(
                facecolor=colour,
                label=f"Mask {idx + 1}  ({score:.2f})",
            )
        )

    axes[1].legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=9,
        framealpha=0.8,
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved → {save_path}")

    plt.show()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(image_url: str, text_query: str, save_path: str | None = "output/result.png") -> None:
    """
    Run SAM 3 inference on an image URL with a text prompt and visualize results.

    Parameters
    ----------
    image_url  : str — URL of the image to segment.
    text_query : str — natural-language description of what to segment.
    save_path  : str or None — where to save the output figure (None = don't save).
    """
    print(f"Loading model on {device}...")
    model = Sam3Model.from_pretrained("facebook/sam3", token=hf_token).to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3", token=hf_token)

    print(f"Fetching image from {image_url}...")
    image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")

    print(f'Running inference with query: "{text_query}"')
    inputs = processor(images=image, text=text_query, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=0.5,
        mask_threshold=0.5,
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]

    masks  = [m.cpu().numpy() for m in results["masks"]]
    scores = [s.item() for s in results["scores"]]
    boxes  = [b.cpu().numpy().tolist() for b in results["boxes"]]

    print(f"Found {len(masks)} object(s)")
    for i, (score, box) in enumerate(zip(scores, boxes)):
        print(f"  Mask {i+1}: score={score:.3f}  box={[round(v) for v in box]}")

    # Ensure output directory exists
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    # Side-by-side visualization (saves if save_path given)
    show_image_and_masks(image, masks, scores, text_query=text_query, save_path=save_path)


if __name__ == "__main__":
    run_inference(
        image_url="http://images.cocodataset.org/val2017/000000077595.jpg",
        text_query="ear",
        save_path="output/result.png",
    )
