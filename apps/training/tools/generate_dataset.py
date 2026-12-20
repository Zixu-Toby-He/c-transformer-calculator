#!/usr/bin/env python3
"""生成多步算式的推理链数据。

规则（与数据集中的两条多步示例一致）：
	- 原始操作数为 0~99，共 2~5 个数，运算符只有 + - *，没有括号；
	- 先算最左边的 *，没有 * 时从左到右算 + 或 -；
	- 每次只把一个二元运算化成结果，得到下一步的等价算式；
	- 每个中间数和最终整数都限制在 -99999~99999（负号不算位数），
	  这样整条训练序列和模型输出中的数字都不超过五位。

原有 dataset.txt 不会被修改；生成的 expanded_dataset.txt = 原数据中的合法
记录 + 随机抽样的 3~5 数多步记录。Python 只用于扩充数据，C 训练器不依赖它。
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NUMBER = re.compile(r"-?\d+")


def parse_expression_text(text: str):
	"""解析规范格式的算式文本，例如 '-5 - 4' 或 '1 + 2 * 3'。"""
	parts = text.split()
	if len(parts) < 3 or len(parts) % 2 == 0:
		return None
	values = []
	operators = []
	for index, token in enumerate(parts):
		if index % 2 == 0:
			if NUMBER.fullmatch(token) is None:
				return None
			values.append(int(token))
		elif token in ("+", "-", "*"):
			operators.append(token)
		else:
			return None
	return values, operators


def format_expression(values, operators) -> str:
	text = str(values[0])
	for operator, value in zip(operators, values[1:]):
		text += f" {operator} {value}"
	return text


def simplify(values, operators, limit: int = 99999):
	"""按“乘法优先、其余从左到右”逐级化简，返回每一步的算式和最终值。"""
	current_values = list(values)
	current_ops = list(operators)
	steps = [format_expression(current_values, current_ops)]
	while len(current_values) > 1:
		# 每次只选一个当前最先应该计算的二元运算
		if "*" in current_ops:
			index = current_ops.index("*")
		else:
			index = 0
		left = current_values[index]
		right = current_values[index + 1]
		operator = current_ops[index]
		if operator == "+":
			result = left + right
		elif operator == "-":
			result = left - right
		else:
			result = left * right
		current_values = current_values[:index] + [result] + current_values[index + 2 :]
		current_ops = current_ops[:index] + current_ops[index + 1 :]
		# 中间结果也限制在五位整数内，避免推理链里出现超长数字
		if any(abs(value) > limit for value in current_values):
			return None
		steps.append(format_expression(current_values, current_ops))
	return steps, current_values[0]


def build_record(values, operators, limit: int = 99999):
	"""返回 dataset.txt 使用的完整规范行与元数据；不合法时返回 None。"""
	if not 2 <= len(values) <= 5 or len(operators) != len(values) - 1:
		return None
	if any(operator not in ("+", "-", "*") for operator in operators):
		return None
	if any(value < 0 or value > 99 for value in values):
		return None
	simplified = simplify(values, operators, limit)
	if simplified is None:
		return None
	steps, final_value = simplified
	if abs(final_value) > limit:
		return None
	line = f"{steps[0]} = @ " + " = ".join(steps) + f" $ {final_value}"
	original_tokens = len(line.replace(" ", "")) + 2  # tokenizer 自动加上 # 和 !
	had_negative_step = False
	for step in steps:
		parts = step.split()
		values_in_step = [int(parts[0])] if len(parts) == 1 else parse_expression_text(step)[0]
		had_negative_step = had_negative_step or any(value < 0 for value in values_in_step)
	return line, {
		"operands": len(values),
		"tokens": original_tokens,
		"result": final_value,
		"had_negative_step": had_negative_step,
		"signature": (tuple(values), tuple(operators)),
	}


def read_original(path: Path, limit: int):
	"""只接受能由同一规则重新生成的原有记录，返回 [(line, meta)]。"""
	records = []
	seen = set()
	skipped = 0
	for raw in path.read_text(encoding="utf-8").splitlines():
		line = raw.strip()
		if not line or line.startswith("//"):
			continue
		if " = @ " not in line:
			skipped += 1
			continue
		left_text = line.split(" = @ ", 1)[0]
		parsed = parse_expression_text(left_text)
		if parsed is None:
			skipped += 1
			continue
		built = build_record(parsed[0], parsed[1], limit)
		if built is None or built[0] != line:
			skipped += 1
			continue
		meta = built[1]
		if meta["signature"] in seen:
			continue
		seen.add(meta["signature"])
		meta["source"] = "original"
		records.append((line, meta))
	return records, seen, skipped


def generate_records(
	seen, count: int, operands: int, rng: random.Random, limit: int, max_tokens: int, max_operand: int
):
	records = []
	attempts = 0
	max_attempts = max(1000, count * 50)
	while len(records) < count and attempts < max_attempts:
		attempts += 1
		values = [rng.randint(0, max_operand) for _ in range(operands)]
		operators = [rng.choice(("+", "-", "*")) for _ in range(operands - 1)]
		built = build_record(values, operators, limit)
		if built is None or built[1]["tokens"] > max_tokens:
			continue
		meta = built[1]
		if meta["signature"] in seen:
			continue
		seen.add(meta["signature"])
		meta["source"] = "generated"
		records.append((built[0], meta))
	if len(records) < count:
		raise RuntimeError(f"{operands} 个数的算式只生成了 {len(records)} 条，少于要求的 {count} 条")
	return records


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--original", type=Path, default=ROOT / "apps" / "training" / "resources" / "dataset.txt")
	parser.add_argument("--output", type=Path, default=ROOT / "apps" / "training" / "resources" / "expanded_dataset.txt")
	parser.add_argument("--three", type=int, default=20000, help="随机生成的 3 数算式数量")
	parser.add_argument("--four", type=int, default=30000, help="随机生成的 4 数算式数量")
	parser.add_argument("--five", type=int, default=30000, help="随机生成的 5 数算式数量")
	parser.add_argument("--seed", type=int, default=2026)
	parser.add_argument("--max-tokens", type=int, default=128)
	parser.add_argument("--limit", type=int, default=99999)
	parser.add_argument("--max-operand", type=int, default=99, help="随机原始操作数的最大值（用于逐位课程）")
	args = parser.parse_args()

	rng = random.Random(args.seed)
	original_records, seen, skipped = read_original(args.original, args.limit)
	records = list(original_records)
	for operands, count in ((3, args.three), (4, args.four), (5, args.five)):
		if count > 0:
			records.extend(
				generate_records(seen, count, operands, rng, args.limit, args.max_tokens, args.max_operand)
			)

	args.output.parent.mkdir(parents=True, exist_ok=True)
	# 使用 UTF-8 无 BOM；每行都是规范格式，不写注释，便于 C 端严格校验
	args.output.write_text("\n".join(line for line, _ in records) + "\n", encoding="utf-8", newline="\n")

	by_operands = Counter(meta["operands"] for _, meta in records)
	by_source = Counter(meta["source"] for _, meta in records)
	lengths = [meta["tokens"] for _, meta in records]
	negative_steps = sum(1 for _, meta in records if meta["had_negative_step"])
	print(f"原始合法不重复记录：{len(original_records)}；忽略的原文件行：{skipped}")
	print(f"生成记录：{dict(sorted(by_source.items()))}")
	print(f"按操作数统计：{dict(sorted(by_operands.items()))}")
	print(f"总记录：{len(records)}；token 长度：最短 {min(lengths)}、最长 {max(lengths)}、平均 {sum(lengths) / len(lengths):.1f}")
	print(f"含负数中间步骤的记录：{negative_steps}")
	for operands in (3, 4, 5):
		examples = [line for line, meta in records if meta["operands"] == operands and meta["source"] == "generated"][:2]
		for line in examples:
			print(f"  {operands} 数示例：{line}")
	print(f"已写出：{args.output}")
	print("统计（JSON）：" + json.dumps({
		"total": len(records),
		"by_operands": dict(sorted(by_operands.items())),
		"max_tokens": max(lengths),
		"average_tokens": round(sum(lengths) / len(lengths), 2),
		"negative_step_records": negative_steps,
	}, ensure_ascii=False))


if __name__ == "__main__":
	main()
