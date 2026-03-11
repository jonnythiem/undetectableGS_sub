"""
LPIPS Diversity Script
======================
Computes average pairwise LPIPS (perceptual diversity) within each prompt group.

Folder structure:
    folder/
        0.png  ...  99.png    → prompt 0
        100.png ... 199.png   → prompt 1
        ...
        900.png ... 999.png   → prompt 9

Install dependencies:
    pip install lpips torch torchvision Pillow pandas tqdm

Usage:
    python compute_lpips.py --folder /path/to/folder
    python compute_lpips.py --folder /path/to/folder --max_pairs 500 --output results.csv
"""

import argparse
import random
from itertools import combinations
from pathlib import Path

import json
import lpips
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
 
# ── Config ────────────────────────────────────────────────────────────────────
IMAGES_PER_PROMPT = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_image(path: Path, size: int = 256) -> torch.Tensor:
    """Load an image and convert to an LPIPS-compatible tensor in [-1, 1]."""
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),                      # [0, 1]
        transforms.Normalize([0.5, 0.5, 0.5],      # → [-1, 1]
                             [0.5, 0.5, 0.5]),
    ])
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0).to(DEVICE)  # (1, C, H, W)


def get_prompt_groups(folder: Path) -> dict[int, list[Path]]:
    """
    Group images by prompt index based on filename.
    Images 0-99 -> prompt 0, 100-199 -> prompt 1, etc.
    """
    groups: dict[int, list[Path]] = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            continue
        try:
            idx = int(path.stem)
        except ValueError:
            continue
        prompt_id = idx // IMAGES_PER_PROMPT
        groups.setdefault(prompt_id, []).append(path)

    # Sort images within each group by index
    for prompt_id in groups:
        groups[prompt_id].sort(key=lambda p: int(p.stem))

    return dict(sorted(groups.items()))


# ── Core computation ──────────────────────────────────────────────────────────
def compute_diversity(folder: Path, loss_fn, img_size: int,
                      max_pairs: int) -> pd.DataFrame:
    """
    For each prompt group, compute LPIPS for all (or sampled) image pairs
    and return a DataFrame with one row per pair.
    """
    groups = get_prompt_groups(folder)
    print(f"Found {len(groups)} prompt groups: "
          f"{[f'prompt_{k} ({len(v)} imgs)' for k, v in groups.items()]}\n")

    rows = []
    for prompt_id, images in groups.items():
        all_pairs = list(combinations(range(len(images)), 2))

        if len(all_pairs) > max_pairs:
            sampled_pairs = random.sample(all_pairs, max_pairs)
            print(f"Prompt {prompt_id}: {len(all_pairs)} pairs -> "
                  f"sampling {max_pairs}")
        else:
            sampled_pairs = all_pairs
            print(f"Prompt {prompt_id}: computing all {len(all_pairs)} pairs")

        prompt_scores = []
        for i, j in tqdm(sampled_pairs, desc=f"  Prompt {prompt_id}",
                         leave=False):
            t_i = load_image(images[i], img_size)
            t_j = load_image(images[j], img_size)
            with torch.no_grad():
                score = loss_fn(t_i, t_j).item()
            prompt_scores.append(score)
            rows.append({
                "prompt_id": prompt_id,
                "image_a": images[i].name,
                "image_b": images[j].name,
                "lpips": score,
            })

        mean = sum(prompt_scores) / len(prompt_scores)
        print(f"  -> mean diversity LPIPS = {mean:.4f}\n")

    return pd.DataFrame(rows)


# ── Summary ───────────────────────────────────────────────────────────────────
def print_summary(df: pd.DataFrame):
    print("=" * 50)
    print("SUMMARY - Mean pairwise LPIPS per prompt")
    print("=" * 50)
    per_prompt = df.groupby("prompt_id")["lpips"].agg(
        Mean="mean", Std="std", Min="min", Max="max"
    )
    print(per_prompt.to_string())
    print("-" * 50)
    print(f"Overall  mean={df['lpips'].mean():.4f}  "
          f"std={df['lpips'].std():.4f}  "
          f"min={df['lpips'].min():.4f}  "
          f"max={df['lpips'].max():.4f}")
    print("=" * 50)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Compute intra-prompt LPIPS diversity for a flat image folder."
    )
    parser.add_argument("--folder", type=str, default="/home/thietj22/mgsga/lpips/PRC",
                        help="Path to folder containing 0.png to 999.png.")
    parser.add_argument("--images_per_prompt", type=int, default=100,
                        help="Number of images per prompt group (default: 100).")
    parser.add_argument("--net", type=str, default="alex",
                        choices=["alex", "vgg", "squeeze"],
                        help="LPIPS backbone network (default: alex).")
    parser.add_argument("--img_size", type=int, default=256,
                        help="Resize images to this square size (default: 256).")
    parser.add_argument("--max_pairs", type=int, default=None,
                        help="Max random pairs per prompt. Defaults to all pairs "
                             "(4950 for 100 images). Set lower for speed.")
    parser.add_argument("--output", type=str, default="lpips_results",
                        help="Output CSV path (default: lpips_results).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for pair sampling (default: 42).")
    args = parser.parse_args()

    global IMAGES_PER_PROMPT
    IMAGES_PER_PROMPT = args.images_per_prompt

    random.seed(args.seed)

    folder = Path(args.folder)
    assert folder.is_dir(), f"Folder not found: {folder}"

    # Default max_pairs = all pairs (4950 for 100 images)
    n = args.images_per_prompt
    max_pairs = args.max_pairs if args.max_pairs is not None else n * (n - 1) // 2

    print(f"Device  : {DEVICE}")
    print(f"Net     : {args.net}")
    print(f"Folder  : {folder}")
    print(f"Pairs   : up to {max_pairs} per prompt\n")

    loss_fn = lpips.LPIPS(net=args.net).to(DEVICE)
    loss_fn.eval()

    df = compute_diversity(folder, loss_fn, args.img_size, max_pairs)
    print_summary(df)

    df.to_csv(args.output+".csv", index=False)

    #save summary
    summary = f"mean={df['lpips'].mean():.4f} std={df['lpips'].std():.4f}  "
    with open(args.output+".txt", 'w') as f:
        f.write(summary)
    
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()