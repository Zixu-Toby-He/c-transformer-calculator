#!/usr/bin/env python3
"""从最终 1M 权重读取训练后的 token 词嵌入，画热图与主成分散点图。

输出：docs/note/figs/token_embeddings.png
模型文件头固定 32 字节；紧随其后是 transformer_model_t 的 float 数组，
其开头就是 token_embedding[18][128]。
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "apps" / "predicting" / "resources" / "model.bin"
OUT = ROOT / "docs" / "note" / "figs" / "token_embeddings.png"
CHARS = "0123456789+-*=@$#!"


def load_token_embeddings(model_path: Path):
	raw = model_path.read_bytes()
	header = struct.unpack("<IHHHHHHHHIIf", raw[:32])
	vocab, width = header[3], header[5]
	if header[1] != 2 or vocab != len(CHARS) or width != 128:
		raise SystemExit(f"权重格式不符：version={header[1]} vocab={vocab} d_model={width}")
	embeddings = np.frombuffer(raw, dtype="<f4", count=vocab * width, offset=32).reshape(vocab, width)
	return embeddings.astype(np.float64)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--model", type=Path, default=MODEL)
	parser.add_argument("--out", type=Path, default=OUT)
	args = parser.parse_args()
	embeddings = load_token_embeddings(args.model)
	normed = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
	cosine = normed @ normed.T
	np.fill_diagonal(cosine, np.nan)

	centered = embeddings - embeddings.mean(axis=0)
	u, singular, _ = np.linalg.svd(centered, full_matrices=False)
	points = u[:, :2] * singular[:2]
	ratios = singular[:2] ** 2 / np.sum(singular ** 2)

	fig, (left, right) = plt.subplots(1, 2, figsize=(14.0, 6.3), dpi=170, gridspec_kw={"width_ratios": [1.45, 1.0]})
	image = left.imshow(embeddings, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
	left.set_yticks(range(len(CHARS)), [f"'{c}'" for c in CHARS], fontsize=9)
	left.set_xlabel("Embedding dimension (0-127)")
	left.set_title("Learned token embeddings: full 18 x 128 matrix")
	left.set_xticks([0, 31, 63, 95, 127])
	fig.colorbar(image, ax=left, shrink=0.82, pad=0.02, label="Learned value")
	left.axvline(5.5, color="#374151", linewidth=0.7, linestyle=":")

	digit = np.arange(10)
	other = np.arange(10, len(CHARS))
	right.scatter(points[digit, 0], points[digit, 1], s=55, c="#2563eb", label="digits 0-9", zorder=3)
	right.scatter(points[other, 0], points[other, 1], s=55, c="#ea580c", label="operators / delimiters", zorder=3)
	label_offsets = {
		"0": (-12, 3), "1": (4, -9), "2": (4, 2), "3": (4, -4),
		"4": (-12, -2), "5": (4, -8), "6": (-2, 6), "7": (4, 1), "8": (-12, -1),
		"9": (4, 2), "+": (4, 2), "-": (4, 2), "*": (4, 2), "=": (4, 2),
		"@": (4, 2), "$": (4, 2), "#": (4, 2), "!": (4, 2),
	}
	for index, char in enumerate(CHARS):
		right.annotate(char, points[index], xytext=label_offsets[char], textcoords="offset points", fontsize=8)
	right.axvline(0, color="black", linewidth=0.5, alpha=0.35)
	right.axhline(0, color="black", linewidth=0.5, alpha=0.35)
	right.set_xlabel(f"PC1 ({ratios[0] * 100:.1f}% variance)")
	right.set_ylabel(f"PC2 ({ratios[1] * 100:.1f}% variance)")
	right.set_title("PCA of 18 learned token embeddings")
	right.grid(alpha=0.2)
	right.legend(fontsize=8, loc="best")

	# 在图中给出帮助读者核对正文数值的统计
	digit_pair_mean = float(np.nanmean(cosine[:10, :10]))
	digit_other_mean = float(np.nanmean(cosine[:10, 10:]))
	left.text(
		0.985, 0.02,
		f"digit-digit mean cosine: {digit_pair_mean:.3f}\n"
		f"digit-non-digit mean cosine: {digit_other_mean:.3f}",
		transform=left.transAxes, ha="right", va="bottom", fontsize=7.5,
		bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#9ca3af", "alpha": 0.9},
	)
	fig.suptitle("Token embeddings learned by the final 1M-parameter Transformer", fontsize=13)
	fig.tight_layout()
	args.out.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(args.out, bbox_inches="tight")
	plt.close(fig)
	print(f"已写出 {args.out}")
	print(f"前两个主成分解释方差：{ratios[0] * 100:.2f}% + {ratios[1] * 100:.2f}% = {ratios.sum() * 100:.2f}%")
	print(f"数字-数字平均余弦：{digit_pair_mean:.4f}")
	print(f"数字-非数字平均余弦：{digit_other_mean:.4f}")


if __name__ == "__main__":
	main()
