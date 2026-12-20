#!/usr/bin/env python3
"""纯 C 实现之前的 PyTorch 对照试验；不是训练或运行 C 程序所必需的依赖。

默认读取 expanded_dataset.txt，任务包括两数算式和 3~5 数多步推理链。
用法示例：
	python apps/training/tools/prototype.py --epochs 20 --dim 64 --layers 2 --heads 4 --ff 128
"""

import argparse
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from generate_dataset import build_record, parse_expression_text

TOKEN_CHARS = "0123456789+-*=@$#!"
STOI = {char: index for index, char in enumerate(TOKEN_CHARS)}


class Block(nn.Module):
	"""Pre-LN 的因果自注意力块，前馈网络使用 ReLU。"""

	def __init__(self, dim: int, heads: int, ff: int):
		super().__init__()
		self.heads = heads
		self.dim = dim
		self.ln1 = nn.LayerNorm(dim)
		self.qkv = nn.Linear(dim, 3 * dim)
		self.out = nn.Linear(dim, dim)
		self.ln2 = nn.LayerNorm(dim)
		self.fc1 = nn.Linear(dim, ff)
		self.fc2 = nn.Linear(ff, dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		batch, length, dim = x.shape
		q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=2)
		# [B, T, D] -> [B, H, T, D/H]，再在相邻的数位上计算因果注意力
		q = q.view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
		k = k.view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
		v = v.view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
		attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
		attention = attention.transpose(1, 2).contiguous().view(batch, length, dim)
		x = x + self.out(attention)
		return x + self.fc2(F.relu(self.fc1(self.ln2(x))))


class PrototypeTransformer(nn.Module):
	"""与正式 C 模型同结构的 decoder-only 字符级 Transformer。"""

	def __init__(self, vocab: int, dim: int, layers: int, heads: int, ff: int, max_len: int):
		super().__init__()
		self.token_embedding = nn.Embedding(vocab, dim)
		self.position_embedding = nn.Embedding(max_len, dim)
		self.blocks = nn.ModuleList([Block(dim, heads, ff) for _ in range(layers)])
		self.final_norm = nn.LayerNorm(dim)
		self.output = nn.Linear(dim, vocab, bias=False)
		# 输入嵌入和输出投影共享权重，这是一个常用的紧凑语言模型设计
		self.output.weight = self.token_embedding.weight
		self.apply(self._initialize)
		# 把残差分支的输出投影初始化为零，开始时接近恒等映射
		for block in self.blocks:
			nn.init.zeros_(block.out.weight)
			nn.init.zeros_(block.fc2.weight)

	@staticmethod
	def _initialize(module: nn.Module) -> None:
		if isinstance(module, (nn.Linear, nn.Embedding)):
			nn.init.normal_(module.weight, mean=0.0, std=0.02)

	def forward(self, tokens: torch.Tensor) -> torch.Tensor:
		positions = torch.arange(tokens.shape[1])
		hidden = self.token_embedding(tokens) + self.position_embedding(positions)
		for block in self.blocks:
			hidden = block(hidden)
		return self.output(self.final_norm(hidden))


def load_records(path: Path):
	"""读取规范训练记录，用生成器同一套规则验证，并去重。"""
	records = []
	seen = set()
	for raw in path.read_text(encoding="utf-8").splitlines():
		line = raw.strip()
		if not line or line.startswith("//") or " = @ " not in line:
			continue
		parsed = parse_expression_text(line.split(" = @ ", 1)[0])
		if parsed is None:
			continue
		built = build_record(parsed[0], parsed[1])
		if built is None or built[0] != line or built[1]["signature"] in seen:
			continue
		seen.add(built[1]["signature"])
		normalized = line.split(" = @ ", 1)[0]
		category = parsed[1][0] if len(parsed[0]) == 2 else "multi"
		records.append({
			"normalized": normalized,
			"category": category,
			"operands": len(parsed[0]),
			"tokens": [STOI[char] for char in f"# {line} !" if char != " "],
		})
	return records


def split_bucket(normalized: str, modulus: int) -> int:
	value = 0
	for byte in "".join(normalized.split()).encode("ascii"):
		value = (value * 131 + byte) & 0xFFFFFFFF
	return value % modulus


def make_batch(sequences: list[list[int]], indices: list[int], max_len: int):
	"""仅对 @ 之后的答案区间计算交叉熵；@ 之前是已知题面，不要求模型背诵。"""
	inputs = torch.zeros((len(indices), max_len - 1), dtype=torch.long)
	targets = torch.full((len(indices), max_len - 1), -100, dtype=torch.long)
	for row, index in enumerate(indices):
		sequence = sequences[index]
		inputs[row, : len(sequence) - 1] = torch.tensor(sequence[:-1])
		think_position = sequence.index(STOI["@"])
		targets[row, think_position : len(sequence) - 1] = torch.tensor(sequence[think_position + 1 :])
	return inputs, targets


def evaluate(model: nn.Module, records):
	"""贪心生成到 ! 为止，分别统计两数 + - * 与多步题的整题正确率。"""
	model.eval()
	correct = Counter()
	total = Counter()
	multi_by_operands = Counter()
	examples = []
	with torch.no_grad():
		for record in records:
			sequence = record["tokens"]
			begin = sequence.index(STOI["@"])
			prompt = torch.tensor([sequence[: begin + 1]])
			generated = []
			for _ in range(128):
				next_token = int(model(prompt)[0, -1].argmax())
				generated.append(next_token)
				prompt = torch.cat((prompt, torch.tensor([[next_token]])), dim=1)
				if next_token == STOI["!"]:
					break
			ok = generated == sequence[begin + 1 :]
			category = record["category"]
			correct[category] += int(ok)
			total[category] += 1
			if category == "multi":
				multi_by_operands[record["operands"]] += int(ok)
			if not ok and len(examples) < 3 and category == "multi":
				prediction = "".join(TOKEN_CHARS[token] for token in generated)
				expected = "".join(TOKEN_CHARS[token] for token in sequence[begin + 1 :])
				examples.append((record["normalized"], prediction, expected))
	return correct, total, multi_by_operands, examples


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "training" / "resources" / "expanded_dataset.txt")
	parser.add_argument("--dim", type=int, default=64)
	parser.add_argument("--layers", type=int, default=2)
	parser.add_argument("--heads", type=int, default=4)
	parser.add_argument("--ff", type=int, default=128)
	parser.add_argument("--epochs", type=int, default=20)
	parser.add_argument("--batch", type=int, default=128)
	parser.add_argument("--lr", type=float, default=0.003)
	parser.add_argument("--weight-decay", type=float, default=0.01)
	parser.add_argument("--split-modulus", type=int, default=500)
	parser.add_argument("--threads", type=int, default=14)
	parser.add_argument("--seed", type=int, default=2026)
	parser.add_argument("--eval-every", type=int, default=5)
	args = parser.parse_args()

	torch.set_num_threads(args.threads)
	random.seed(args.seed)
	torch.manual_seed(args.seed)
	records = load_records(args.data)
	train_records = [record for record in records if split_bucket(record["normalized"], args.split_modulus) != 0]
	test_records = [record for record in records if split_bucket(record["normalized"], args.split_modulus) == 0]
	train_sequences = [record["tokens"] for record in train_records]
	max_len = max(map(len, train_sequences)) + 1
	print(f"题目 {len(records)}，训练 {len(train_records)}，测试 {len(test_records)}，最长序列 {max_len - 1}，位置表大小 {max_len}")
	print("训练集类别", dict(Counter(record["category"] for record in train_records)))
	print("测试集类别", dict(Counter(record["category"] for record in test_records)))

	model = PrototypeTransformer(len(TOKEN_CHARS), args.dim, args.layers, args.heads, args.ff, max_len)
	print("参数量", sum(parameter.numel() for parameter in model.parameters()))
	optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
	steps_per_epoch = math.ceil(len(train_sequences) / args.batch)
	scheduler = torch.optim.lr_scheduler.OneCycleLR(
		optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.08
	)
	started = time.time()
	for epoch in range(1, args.epochs + 1):
		model.train()
		order = list(range(len(train_sequences)))
		random.shuffle(order)
		loss_sum = 0.0
		for start in range(0, len(order), args.batch):
			inputs, targets = make_batch(train_sequences, order[start : start + args.batch], max_len)
			logits = model(inputs)
			loss = F.cross_entropy(logits.reshape(-1, len(TOKEN_CHARS)), targets.reshape(-1), ignore_index=-100)
			optimizer.zero_grad()
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			optimizer.step()
			scheduler.step()
			loss_sum += loss.item() * len(order[start : start + args.batch])
		if epoch % args.eval_every == 0 or epoch == args.epochs:
			correct, total, multi_by_operands, examples = evaluate(model, test_records)
			all_correct = sum(correct.values())
			all_total = sum(total.values())
			rates = " ".join(f"{category}:{correct[category]}/{total[category]}" for category in ("+", "-", "*", "multi"))
			multi_parts = " ".join(f"{count}:{multi_by_operands[count]}" for count in (3, 4, 5))
			print(
				f"epoch {epoch:3d} loss {loss_sum / len(order):.4f} 测试 {all_correct}/{all_total} "
				f"({all_correct / all_total:.2%}) {rates} 多步按操作数 {multi_parts} 用时 {time.time() - started:.1f}s",
				flush=True,
			)
			for example in examples:
				print("	错误示例", example)


if __name__ == "__main__":
	main()
