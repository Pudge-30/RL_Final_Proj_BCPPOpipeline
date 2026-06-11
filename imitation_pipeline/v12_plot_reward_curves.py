from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from imitation_pipeline.common import resolve_project_path


def plot_curve(out_dir: Path, prefix: str, title: str) -> None:
    csv_path = out_dir / f"{prefix}.reward_curve.csv"
    if not csv_path.exists():
        print(f"[curve] missing {csv_path}", flush=True)
        return

    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step = int(float(row["total_timesteps"]))
            rows.append((step / 1_000_000, float(row["ep_rew_mean"])))
    if not rows:
        return

    xs = [row[0] for row in rows]
    ys = [row[1] for row in rows]
    window = 25
    rolling = []
    for idx in range(len(ys)):
        lo = max(0, idx - window + 1)
        rolling.append(sum(ys[lo : idx + 1]) / (idx - lo + 1))

    fig, ax = plt.subplots(figsize=(12, 6), dpi=160)
    ax.plot(xs, ys, color="#9aa8b5", linewidth=0.9, alpha=0.45, label="raw ep_rew_mean")
    ax.plot(xs, rolling, color="#1f6f8b", linewidth=2.1, label=f"rolling mean ({window})")
    for x in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]:
        ax.axvline(x, color="#d7dde3", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_title(title)
    ax.set_xlabel("Training timesteps from branch start (millions)")
    ax.set_ylabel("Episode reward mean")
    ax.grid(True, color="#edf1f4", linewidth=0.8)
    ax.legend(loc="best")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        path = out_dir / f"{prefix}_full_reward_curve.{suffix}"
        fig.savefig(path)
        print(f"[curve] wrote {path}", flush=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot V12 branch reward curves.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out_dir = resolve_project_path(args.output_dir)
    plot_curve(out_dir, "bc_v12a_v6a125_kl_bc_sparse002", "V12A V6A12.5M + teacher KL + BC replay")
    plot_curve(out_dir, "bc_v12b_v9c_bc_kl_bc_puresparse", "V12B V9C BC-only + teacher KL + BC replay")


if __name__ == "__main__":
    main()
