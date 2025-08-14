#!/usr/bin/env python3
"""
Parse picture/result.md and create charts comparing TTFT and quality metrics
for each dataset (wikimqa, musique, samsum, ...). Saves images to picture/.
"""

import os
import re
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


RESULT_MD_PATH = "/home/jambo/Lab/CacheBlend/CacheBlend/picture/result.md"
OUTPUT_DIR = "/home/jambo/Lab/CacheBlend/CacheBlend/picture"


def parse_result_md(md_path: str) -> List[Dict[str, object]]:
    """Parse the result.md file into a list of dataset result dicts.

    Each dict contains:
      - dataset: str
      - ttft_cache: float
      - ttft_full: float
      - metric_name: str  ("F1 Score" or "ROUGE-L")
      - quality_cache: float
      - quality_full: float
    """
    if not os.path.exists(md_path):
        raise FileNotFoundError(f"Result file not found: {md_path}")

    with open(md_path, "r", encoding="utf-8") as f:
        # keep non-empty lines, strip whitespace
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    results: List[Dict[str, object]] = []
    i = 0

    def extract_float_after_colon(text: str) -> float:
        # Extract the first float after ':'
        if ":" in text:
            part = text.split(":", 1)[1].strip()
        else:
            part = text
        # Remove trailing characters not part of number
        m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", part)
        if not m:
            raise ValueError(f"Cannot parse float from: {text}")
        return float(m.group(0))

    while i < len(lines):
        line = lines[i]
        if line.lower().startswith("python example/"):
            # e.g., "python example/blend_musique.py"
            m = re.search(r"blend_([\w-]+)\.py", line)
            dataset = m.group(1) if m else f"dataset_{len(results)+1}"

            block: Dict[str, object] = {
                "dataset": dataset,
                "metric_name": None,  # set when seen
            }

            i += 1
            while i < len(lines) and not lines[i].lower().startswith("python example/"):
                cur = lines[i].strip()
                low = cur.lower()

                if low.startswith("ttft with cache"):
                    block["ttft_cache"] = extract_float_after_colon(cur)
                elif low.startswith("ttft with full prefill"):
                    block["ttft_full"] = extract_float_after_colon(cur)
                elif low.startswith("f1 with cache"):
                    block["metric_name"] = "F1 Score"
                    block["quality_cache"] = extract_float_after_colon(cur)
                elif low.startswith("f1 with full prefill"):
                    block.setdefault("metric_name", "F1 Score")
                    block["quality_full"] = extract_float_after_colon(cur)
                elif low.startswith("rl with cache"):
                    block["metric_name"] = "ROUGE-L"
                    block["quality_cache"] = extract_float_after_colon(cur)
                elif low.startswith("rl with full prefill"):
                    block.setdefault("metric_name", "ROUGE-L")
                    block["quality_full"] = extract_float_after_colon(cur)
                i += 1

            # Sanity check required keys
            required = ["ttft_cache", "ttft_full", "metric_name", "quality_cache", "quality_full"]
            missing = [k for k in required if k not in block or block[k] is None]
            if missing:
                raise ValueError(f"Missing fields for dataset '{dataset}': {missing}")

            results.append(block)
            continue  # i already advanced

        i += 1

    if not results:
        raise ValueError("No dataset blocks were parsed from result.md")

    return results


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def create_per_dataset_charts(results: List[Dict[str, object]]) -> List[str]:
    saved_paths: List[str] = []
    for r in results:
        dataset = str(r["dataset"])  # e.g., musique
        ttft_cache = float(r["ttft_cache"])
        ttft_full = float(r["ttft_full"])
        metric_name = str(r["metric_name"])  # F1 Score or ROUGE-L
        q_cache = float(r["quality_cache"])
        q_full = float(r["quality_full"])

        # TTFT bar chart
        plt.figure(figsize=(8, 5))
        methods = ["With Cache", "Full Prefill"]
        vals = [ttft_cache, ttft_full]
        bars = plt.bar(methods, vals, color=["#2E8B57", "#DC143C"], alpha=0.85)
        for b, v in zip(bars, vals):
            plt.text(b.get_x() + b.get_width()/2.0, v + 0.01, f"{v:.3f}s", ha="center", va="bottom", fontsize=11, fontweight="bold")
        speedup = ttft_full / ttft_cache if ttft_cache > 0 else float('inf')
        plt.title(f"{dataset}: TTFT Comparison", fontsize=14, fontweight="bold")
        plt.ylabel("Time to First Token (s)")
        plt.grid(axis="y", alpha=0.3)
        plt.text(0.5, max(vals) * 0.85, f"{speedup:.1f}x faster", ha="center", fontsize=12, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        ttft_path = os.path.join(OUTPUT_DIR, f"ttft_comparison_{dataset}.png")
        plt.tight_layout()
        plt.savefig(ttft_path, dpi=300, bbox_inches="tight")
        plt.close()
        saved_paths.append(ttft_path)

        # Quality bar chart (F1 Score or ROUGE-L)
        plt.figure(figsize=(8, 5))
        methods = ["With Cache", "Full Prefill"]
        vals = [q_cache, q_full]
        colors = ["#4169E1", "#FF6347"]
        bars = plt.bar(methods, vals, color=colors, alpha=0.85)
        for b, v in zip(bars, vals):
            plt.text(b.get_x() + b.get_width()/2.0, v + (0.001 if metric_name.upper().startswith("F1") else 0.0005),
                     f"{v:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        plt.title(f"{dataset}: {metric_name} Comparison", fontsize=14, fontweight="bold")
        plt.ylabel(metric_name)
        # zoom y-range slightly to highlight small differences
        ymin = min(vals) * (0.995 if metric_name.upper().startswith("F1") else 0.998)
        ymax = max(vals) * (1.005 if metric_name.upper().startswith("F1") else 1.002)
        if ymin > 0 and ymax > ymin:
            plt.ylim(ymin, ymax)
        plt.grid(axis="y", alpha=0.3)
        quality_path = os.path.join(OUTPUT_DIR, f"quality_comparison_{dataset}.png")
        plt.tight_layout()
        plt.savefig(quality_path, dpi=300, bbox_inches="tight")
        plt.close()
        saved_paths.append(quality_path)

    return saved_paths


def create_aggregated_ttft_chart(results: List[Dict[str, object]]) -> str:
    datasets = [str(r["dataset"]) for r in results]
    ttft_c = [float(r["ttft_cache"]) for r in results]
    ttft_f = [float(r["ttft_full"]) for r in results]

    x = list(range(len(datasets)))
    width = 0.35

    plt.figure(figsize=(12, 6))
    bars1 = plt.bar([xi - width/2 for xi in x], ttft_c, width, label="With Cache", color="#2E8B57", alpha=0.85)
    bars2 = plt.bar([xi + width/2 for xi in x], ttft_f, width, label="Full Prefill", color="#DC143C", alpha=0.85)

    for bar in bars1 + bars2:
        v = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, v + 0.01, f"{v:.3f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # annotate speedup per dataset above the pair
    for xi, c, f in zip(x, ttft_c, ttft_f):
        if c > 0:
            sp = f / c
            plt.text(xi, max(c, f) * 1.02, f"{sp:.1f}x", ha="center", fontsize=9, fontweight="bold")

    plt.xticks(x, datasets)
    plt.ylabel("TTFT (s)")
    plt.title("TTFT Comparison Across Datasets", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "ttft_comparison_all.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def create_single_dashboard_with_legends(results: List[Dict[str, object]]) -> str:
    """Create a single figure that includes:
    - Left: TTFT grouped bars per dataset (With Cache vs Full Prefill)
    - Right: Quality metric (F1/ROUGE-L) grouped bars per dataset
    The legend explains dataset colors and method hatches.
    """
    datasets = [str(r["dataset"]) for r in results]
    ttft_cache = [float(r["ttft_cache"]) for r in results]
    ttft_full = [float(r["ttft_full"]) for r in results]
    metric_names = [str(r["metric_name"]) for r in results]
    qual_cache = [float(r["quality_cache"]) for r in results]
    qual_full = [float(r["quality_full"]) for r in results]

    # Colors per dataset
    cmap = plt.get_cmap("tab10")
    colors = {ds: cmap(i % 10) for i, ds in enumerate(datasets)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Hatches for methods
    hatch_cache = "//"
    hatch_full = "\\\\"

    # Left subplot: TTFT
    x = list(range(len(datasets)))
    width = 0.35
    bars_cache = []
    bars_full = []
    for i, ds in enumerate(datasets):
        b1 = ax1.bar(x[i] - width/2, ttft_cache[i], width, color=colors[ds], alpha=0.9, hatch=hatch_cache, edgecolor='black')
        b2 = ax1.bar(x[i] + width/2, ttft_full[i], width, color=colors[ds], alpha=0.9, hatch=hatch_full, edgecolor='black')
        bars_cache.append(b1)
        bars_full.append(b2)
        # annotate values
        ax1.text(x[i] - width/2, ttft_cache[i] + 0.01, f"{ttft_cache[i]:.3f}s", ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.text(x[i] + width/2, ttft_full[i] + 0.01, f"{ttft_full[i]:.3f}s", ha='center', va='bottom', fontsize=9, fontweight='bold')
        # annotate speedup
        if ttft_cache[i] > 0:
            sp = ttft_full[i] / ttft_cache[i]
            ax1.text(x[i], max(ttft_cache[i], ttft_full[i]) * 1.05, f"{sp:.1f}x", ha='center', fontsize=9, fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylabel('TTFT (seconds)')
    ax1.set_title('TTFT Across Datasets', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    # Right subplot: Quality (F1 / ROUGE-L)
    bars_q_cache = []
    bars_q_full = []
    for i, ds in enumerate(datasets):
        b1 = ax2.bar(x[i] - width/2, qual_cache[i], width, color=colors[ds], alpha=0.9, hatch=hatch_cache, edgecolor='black')
        b2 = ax2.bar(x[i] + width/2, qual_full[i], width, color=colors[ds], alpha=0.9, hatch=hatch_full, edgecolor='black')
        bars_q_cache.append(b1)
        bars_q_full.append(b2)
        # annotate values
        ax2.text(x[i] - width/2, qual_cache[i] + 0.0005, f"{qual_cache[i]:.4f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax2.text(x[i] + width/2, qual_full[i] + 0.0005, f"{qual_full[i]:.4f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
        # annotate metric type just above center
        ax2.text(x[i], max(qual_cache[i], qual_full[i]) * 1.02, metric_names[i].upper(), ha='center', fontsize=8, fontweight='bold')

    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets)
    ax2.set_ylabel('Quality (F1 / ROUGE-L)')
    ax2.set_title('Quality Across Datasets', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Build legends: dataset colors and method hatches
    from matplotlib.patches import Patch
    dataset_patches = [Patch(facecolor=colors[ds], edgecolor='black', label=ds) for ds in datasets]
    method_patches = [
        Patch(facecolor='white', edgecolor='black', hatch=hatch_cache, label='With Cache'),
        Patch(facecolor='white', edgecolor='black', hatch=hatch_full, label='Full Prefill'),
    ]

    # Place combined legend below the plots
    first_legend = fig.legend(handles=dataset_patches, loc='upper center', bbox_to_anchor=(0.5, 1.04), ncol=min(5, len(dataset_patches)), title='Datasets')
    second_legend = fig.legend(handles=method_patches, loc='upper center', bbox_to_anchor=(0.5, 1.10), ncol=2, title='Methods')
    fig.add_artist(first_legend)

    fig.suptitle('CacheBlend Results: TTFT and Quality (Single Figure)', fontsize=16, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(OUTPUT_DIR, 'performance_dashboard.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def main() -> None:
    print("Parsing results and creating charts...")
    ensure_output_dir(OUTPUT_DIR)
    results = parse_result_md(RESULT_MD_PATH)

    saved = []
    saved += create_per_dataset_charts(results)
    saved.append(create_aggregated_ttft_chart(results))
    saved.append(create_single_dashboard_with_legends(results))

    print("Saved charts:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()


