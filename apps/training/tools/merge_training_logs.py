#!/usr/bin/env python3
"""把分段训练的 CSV 日志按 epoch 偏移合并，供 plot_training.py 绘制完整曲线。

例如：
	python apps/training/tools/merge_training_logs.py --out apps/training/run/output/training_log.csv apps/training/run/output/training_log_phase1.csv apps/training/run/output/training_log_phase2.csv
"""

import argparse
import csv
from pathlib import Path


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("logs", type=Path, nargs="+")
	args = parser.parse_args()

	all_rows = []
	fieldnames = None
	offset = 0
	for log in args.logs:
		with log.open(encoding="utf-8", newline="") as handle:
			reader = csv.DictReader(handle)
			if fieldnames is None:
				fieldnames = reader.fieldnames
			elif reader.fieldnames != fieldnames:
				raise SystemExit(f"表头不一致：{log}")
			rows = list(reader)
			local_max = 0
			for row in rows:
				local_epoch = int(row["epoch"])
				local_max = max(local_max, local_epoch)
				copy = dict(row)
				copy["epoch"] = str(local_epoch + offset)
				all_rows.append(copy)
			offset += local_max

	if fieldnames is None:
		raise SystemExit("没有日志")
	args.out.parent.mkdir(parents=True, exist_ok=True)
	with args.out.open("w", encoding="utf-8", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(all_rows)
	print(f"合并 {len(args.logs)} 段日志、{len(all_rows)} 行到 {args.out}")


if __name__ == "__main__":
	main()
