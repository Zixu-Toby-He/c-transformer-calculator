#!/usr/bin/env python3
"""读取正在运行的训练日志，适合人工抽查或作为“新评测事件”的唤醒器。

例子（在项目根目录，经 Makefile）：
	mingw32-make -C apps/training monitor
	mingw32-make -C apps/training wait-eval

--wait-new-eval 会在启动时记录已有评测条数，然后等待 CSV 中出现下一条评测记录；
训练结束/崩溃本身由启动训练的后台任务完成事件负责。本工具不修改训练状态。
"""

import argparse
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def read_rows(path: Path):
	if not path.exists():
		return []
	try:
		with path.open(encoding="utf-8", newline="") as handle:
			return list(csv.DictReader(handle))
	except (OSError, csv.Error):
		# 训练器可能正在写最后一行，下一次轮询再读
		return []


def eval_rows(rows):
	return [row for row in rows if str(row.get("test_total", "")).strip()]


def describe(csv_path: Path, console_path: Path):
	rows = read_rows(csv_path)
	evals = eval_rows(rows)
	if rows:
		last = rows[-1]
		print(
			f"最新训练行：epoch {last.get('epoch')} | loss {last.get('train_loss')} | "
			f"beta {last.get('softplus_beta')} | 低梯度 {last.get('inactive_percent')}%"
		)
	if evals:
		last_eval = evals[-1]
		total = int(last_eval["test_total"])
		exact = int(last_eval["test_exact"])
		print(
			f"最新评测：epoch {last_eval['epoch']} | {exact}/{total} = "
			f"{100.0 * exact / max(1, total):.2f}% | "
			f"+ {last_eval.get('plus_correct')}/{last_eval.get('plus_total')} "
			f"- {last_eval.get('minus_correct')}/{last_eval.get('minus_total')} "
			f"* {last_eval.get('mul_correct')}/{last_eval.get('mul_total')} "
			f"多步 {last_eval.get('multistep_correct')}/{last_eval.get('multistep_total')}"
		)
	else:
		print("尚无评测记录（评测间隔尚未到）。")
	if console_path.exists():
		try:
			raw = console_path.read_bytes()
			# Windows PowerShell 的 *> 重定向通常是带 BOM 的 UTF-16LE
			encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
			lines = raw.decode(encoding, errors="replace").splitlines()
			for line in reversed(lines):
				if line.startswith("epoch") or line.startswith("训练完成"):
					print("控制台：" + line)
					break
		except OSError:
			pass
	return len(evals)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--csv", type=Path, default=ROOT / "apps" / "training" / "run" / "output" / "training_log.csv")
	parser.add_argument("--console", type=Path, default=ROOT / "apps" / "training" / "run" / "output" / "training_console.txt")
	parser.add_argument("--wait-new-eval", action="store_true")
	parser.add_argument("--interval", type=float, default=10.0)
	parser.add_argument("--timeout", type=float, default=0.0, help="等待超时秒数，0 表示不超时")
	args = parser.parse_args()

	if not args.wait_new_eval:
		describe(args.csv, args.console)
		return
	start_count = len(eval_rows(read_rows(args.csv)))
	started = time.time()
	while True:
		count = len(eval_rows(read_rows(args.csv)))
		if count > start_count:
			print(f"检测到新的评测事件（评测记录 {start_count} -> {count}）")
			describe(args.csv, args.console)
			return
		if args.timeout > 0 and time.time() - started >= args.timeout:
			print("等待新评测事件超时，未发现新的评测行。")
			raise SystemExit(2)
		time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
	main()
