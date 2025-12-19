#!/usr/bin/env python3
"""
Create a radar/polygon plot for human-study per-emotion accuracies.

Reads: human/meta.json (created by create_human_meta.py)
Writes: human/perf_poly.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent
HUMAN_DIR = PROJECT_ROOT / "human"


def main() -> int:
    meta_path = HUMAN_DIR / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"human/meta.json not found. Run: python3 create_human_meta.py")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    acc = meta.get("benchmarks", {}).get("accuracy")
    if not isinstance(acc, dict) or not acc:
        raise SystemExit("No benchmarks.accuracy found in human/meta.json")

    labels = meta.get("stats", {}).get("labels")
    if not isinstance(labels, list) or not labels:
        labels = [k for k in acc.keys() if k != "overall"]

    labels = [str(l) for l in labels if l != "overall"]
    if not labels:
        raise SystemExit("No per-class accuracies found to plot.")

    values = [float(acc.get(lbl, 0.0)) for lbl in labels]

    # close polygon
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    values += values[:1]

    scope = meta.get("scope", {}) or {}
    dataset = scope.get("dataset_filter") or "ALL"
    people = scope.get("person_filter")
    title = f"Human SER (dataset={dataset})"
    if isinstance(people, list) and people:
        if len(people) <= 3:
            title += f" | people={','.join(map(str, people))}"
        else:
            title += f" | people={len(people)}"
    overall = acc.get("overall")
    if overall is not None:
        try:
            title += f" | overall={float(overall):.3f}"
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    grid_color = "#d3d3d3"
    ax.set_facecolor("#f7f9fb")
    ax.spines["polar"].set_visible(False)
    ax.grid(color=grid_color, linestyle="--", linewidth=0.8, alpha=0.9, zorder=5)

    color = "#1f77b4"
    ax.plot(angles, values, linewidth=2.6, linestyle="-", color=color, zorder=6)
    ax.fill(angles, values, alpha=0.20, color=color, zorder=2)
    ax.scatter(angles, values, s=45, color=color, edgecolors="#0f1c2d", linewidth=0.6, zorder=7)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="#607080", fontsize=9)
    ax.tick_params(axis="y", colors="#607080")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=20)

    out_path = HUMAN_DIR / "perf_poly.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

