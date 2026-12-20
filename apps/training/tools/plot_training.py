#!/usr/bin/env python3
"""把 C 训练器生成的 CSV 日志画成学习曲线；仅是可选的可视化工具。

用法：python apps/training/tools/plot_training.py --csv docs/实验数据/1m_training_log.csv --phase 1 --out docs/note/figs/training_curve.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
	root = Path(__file__).resolve().parents[3]
	parser = argparse.ArgumentParser()
	parser.add_argument("--csv", type=Path, default=root / "docs" / "实验数据" / "1m_training_log.csv")
	parser.add_argument("--phase", default="1", help="选择合并日志中的阶段编号，默认 1（从零训练）")
	parser.add_argument("--out", type=Path, default=root / "docs" / "note" / "figs" / "training_curve.png")
	args = parser.parse_args()

	with args.csv.open(encoding="utf-8", newline="") as handle:
		rows = list(csv.DictReader(handle))
	if not rows:
		raise SystemExit("日志中没有数据")
	if "phase" in rows[0]:
		rows = [row for row in rows if str(row["phase"]) == str(args.phase)]
	if not rows:
		raise SystemExit(f"日志中没有 phase={args.phase} 的数据")
	epoch_column = "phase_epoch" if "phase_epoch" in rows[0] else "epoch"
	epochs = [int(row[epoch_column]) for row in rows]
	losses = [float(row["train_loss"]) for row in rows]
	eval_rows = [row for row in rows if row["test_total"].strip()]

	fig, left = plt.subplots(figsize=(10.2, 5.5), dpi=150)
	left.plot(epochs, losses, color="#2563eb", linewidth=2.2, label="Training loss (token cross-entropy)")
	left.set_xlabel("Epoch")
	left.set_ylabel("Training loss", color="#2563eb")
	left.tick_params(axis="y", labelcolor="#2563eb")
	left.grid(alpha=0.22)

	right = left.twinx()
	if eval_rows:
		eval_epochs = [int(row[epoch_column]) for row in eval_rows]

		def accuracy(correct_key: str, total_key: str):
			return [
				100.0 * int(float(row[correct_key])) / max(1.0, float(row[total_key]))
				for row in eval_rows
			]

		right.plot(
			eval_epochs,
			accuracy("test_exact", "test_total"),
			"o-",
			color="#dc2626",
			linewidth=2.0,
			markersize=4,
			label="Held-out exact (all)",
		)
		right.plot(eval_epochs, accuracy("plus_correct", "plus_total"), "s--", color="#16a34a", linewidth=1.2, markersize=3, label="Held-out two-number +")
		right.plot(eval_epochs, accuracy("minus_correct", "minus_total"), "^--", color="#9333ea", linewidth=1.2, markersize=3, label="Held-out two-number -")
		right.plot(eval_epochs, accuracy("mul_correct", "mul_total"), "d--", color="#ea580c", linewidth=1.2, markersize=3, label="Held-out two-number *")
		right.plot(eval_epochs, accuracy("multistep_correct", "multistep_total"), "v-", color="#0891b2", linewidth=2.0, markersize=4, label="Held-out multi-step")
	right.set_ylabel("Held-out exact-match accuracy (%)", color="#dc2626")
	right.set_ylim(0, 103)
	right.tick_params(axis="y", labelcolor="#dc2626")

	handles_left, labels_left = left.get_legend_handles_labels()
	handles_right, labels_right = right.get_legend_handles_labels()
	left.legend(handles_left + handles_right, labels_left + labels_right, loc="center right", fontsize=8, framealpha=0.95)
	left.set_title("Decoder-only Transformer trained in pure C")
	fig.tight_layout()
	args.out.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(args.out, bbox_inches="tight")
	print(f"已写出 {args.out}")


if __name__ == "__main__":
	main()
