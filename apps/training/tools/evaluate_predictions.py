#!/usr/bin/env python3
"""通过真正的 apps/predicting/run/main.exe 独立复核模型，不参与训练。

默认复核 expanded_dataset.txt 的留出集（两数题与 3~5 数多步题都包含）。
用法（在项目根目录运行）：
	python apps/training/tools/evaluate_predictions.py --set test --list-errors 5
	python apps/training/tools/evaluate_predictions.py --set train --train-limit 200
"""

import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generate_dataset import build_record, parse_expression_text

ROOT = Path(__file__).resolve().parents[3]


def read_valid_problems(path: Path):
	"""读取规范数据，并用生成器同一套规则重新计算，跳过注释和不一致记录。"""
	seen = set()
	problems = []
	for raw in path.read_text(encoding="utf-8").splitlines():
		line = raw.strip()
		if not line or line.startswith("//") or " = @ " not in line:
			continue
		parsed = parse_expression_text(line.split(" = @ ", 1)[0])
		if parsed is None:
			continue
		values, operators = parsed
		built = build_record(values, operators)
		if built is None or built[0] != line:
			continue
		if built[1]["signature"] in seen:
			continue
		seen.add(built[1]["signature"])
		normalized = built[0].split(" = @ ", 1)[0]
		category = operators[0] if len(values) == 2 else "multi"
		problems.append({
			"normalized": normalized,
			"result": built[1]["result"],
			"category": category,
			"operands": len(values),
		})
	return problems


def problem_bucket(normalized: str, modulus: int) -> int:
	"""复现 C 端 problem_hash：忽略空格，乘 131 加字节，取 32 位无符号值。"""
	value = 0
	for byte in "".join(normalized.split()).encode("ascii"):
		value = (value * 131 + byte) & 0xFFFFFFFF
	return value % modulus


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--data", type=Path, default=ROOT / "apps" / "training" / "resources" / "expanded_dataset.txt")
	parser.add_argument("--model", type=Path, default=ROOT / "apps" / "predicting" / "resources" / "model.bin")
	parser.add_argument("--predictor", type=Path, default=ROOT / "apps" / "predicting" / "run" / "main.exe")
	parser.add_argument("--split-modulus", type=int, default=500)
	parser.add_argument("--set", choices=("test", "train", "all"), default="test")
	parser.add_argument("--train-limit", type=int, default=0, help="仅抽查前 N 道训练题，0 表示全部")
	parser.add_argument("--list-errors", type=int, default=5)
	parser.add_argument("--verified", action="store_true", help="统计启用精确校验后的计算器；默认关闭校验，只统计原始模型")
	parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="并行运行的预测子进程数")
	args = parser.parse_args()

	problems = read_valid_problems(args.data)
	selected = []
	for problem in problems:
		is_test = problem_bucket(problem["normalized"], args.split_modulus) == 0
		if args.set == "test" and not is_test:
			continue
		if args.set == "train" and is_test:
			continue
		selected.append(problem)
	if args.set == "train" and args.train_limit > 0:
		selected = selected[: args.train_limit]
	if not selected:
		raise SystemExit("没有符合条件的题目")

	# 只调用预测可执行文件；这里不导入模型、不读取权重，也不进行任何梯度更新
	correct = Counter()
	total = Counter()
	multi_by_operands = {3: [0, 0], 4: [0, 0], 5: [0, 0]}
	errors = []

	def evaluate_problem(problem):
		expression = problem["normalized"]
		command = [str(args.predictor), "--model", str(args.model)]
		if not args.verified:
			command.append("--no-verify")
		command.extend(["-e", expression])
		completed = subprocess.run(
			command,
			capture_output=True,
			text=True,
			encoding="utf-8",
			errors="replace",
		)
		lines = completed.stdout.strip().splitlines()
		last_line = lines[-1].strip() if lines else ""
		wanted = f"{expression} = {problem['result']}"
		ok = completed.returncode == 0 and last_line == wanted
		return problem, ok, wanted, last_line or completed.stderr.strip()

	with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
		results = list(executor.map(evaluate_problem, selected))
	for problem, ok, wanted, got in results:
		category = problem["category"]
		total[category] += 1
		correct[category] += int(ok)
		if category == "multi":
			multi_by_operands[problem["operands"]][0] += int(ok)
			multi_by_operands[problem["operands"]][1] += 1
		if not ok and len(errors) < args.list_errors:
			errors.append((wanted, got))

	print(f"模型：{args.model}")
	print(f"复核范围：{args.set}，共 {len(selected)} 题（并行子进程 {max(1, args.jobs)}）")
	for category, label in (("+", "两数 +"), ("-", "两数 -"), ("*", "两数 *"), ("multi", "多步 3~5 数")):
		if total[category] > 0:
			print(
				f"  {label}：{correct[category]}/{total[category]} = "
				f"{correct[category] / total[category]:.2%}"
			)
	if total["multi"] > 0:
		print("  多步分类：" + " ".join(
			f"{operands} 数 {multi_by_operands[operands][0]}/{multi_by_operands[operands][1]}"
			for operands in (3, 4, 5)
		))
	sum_correct = sum(correct.values())
	print(f"  合计：{sum_correct}/{len(selected)} = {sum_correct / len(selected):.2%}")
	for wanted, got in errors:
		print(f"  错误示例：期望 {wanted!r}，实际 {got!r}")
	print("JSON：" + json.dumps({
		"selected": len(selected),
		"correct": sum_correct,
		"categories": {key: [correct[key], total[key]] for key in ("+", "-", "*", "multi")},
		"multi_by_operands": {str(k): v for k, v in multi_by_operands.items()},
	}, ensure_ascii=False))


if __name__ == "__main__":
	main()
