#!/usr/bin/env python3
"""汇总 1M 模型各阶段日志，生成总览 CSV 与四面板可视化。

阶段日志（按发生顺序）：
  training_log.csv         从零训练，104 轮
  training_log_phase2.csv  从第 80 轮最佳权重续训，10 轮
  training_log_phase3.csv  从第 80 轮最佳权重重训 3 轮（产生最终 234/243 权重）
  training_log_phase4.csv  从当前最佳权重续训 24 轮
  training_log_phase5.csv  再续训一轮（存在则自动纳入）

输出：
  docs/1m_training_dashboard.png   四面板总览图
  docs/1m_evaluation_summary.csv   所有评测点（含阶段与累计轮次）
  docs/1m_run_summary.csv          各阶段配置、最佳值和耗时汇总
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN_OUTPUT = ROOT / "apps" / "training" / "run" / "output"

# (阶段编号, 图例名, 日志文件名, 学习率说明, 初始权重说明)
PHASES = [
	("1", "Phase 1: from scratch", "training_log.csv", "max_lr 2.0e-3", "random init"),
	("2", "Phase 2: resume, 10 epochs", "training_log_phase2.csv", "max_lr 5.0e-4", "phase 1 epoch 80"),
	("3", "Phase 3: gentle refine, 3 epochs", "training_log_phase3.csv", "max_lr 1.5e-4", "phase 1 epoch 80"),
	("4", "Phase 4: refine, 24 epochs", "training_log_phase4.csv", "max_lr 1.2e-4", "phase 3 epoch 2"),
	("5", "Phase 5: refine, 3 epochs", "training_log_phase5.csv", "max_lr 8.0e-5", "phase 3 epoch 2"),
]

# 最终正式权重来自第三阶段第 2 轮：234/243。若未来更换来源，改这里即可。
FINAL_LOG = "training_log_phase3.csv"
FINAL_EPOCH = 2
# 正式权重的独立完整复核细项（训练 CSV 只记录多步总数，不记录 3/4/5 数拆分）
FINAL_BY_OPERANDS = {"3": [41, 41], "4": [67, 70], "5": [66, 72]}
FINAL_VERIFIED = "243/243 = 100%"

COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626"]


def read_log(path: Path):
	if not path.exists():
		return []
	with path.open(encoding="utf-8", newline="") as handle:
		rows = list(csv.DictReader(handle))
	return rows if rows and "epoch" in rows[0] and "train_loss" in rows[0] else []


def is_eval(row):
	return str(row.get("test_total", "")).strip() != ""


def pct(correct, total):
	return 100.0 * correct / max(1, total)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
	parser.add_argument("--dashboard", type=Path, default=None)
	args = parser.parse_args()
	out_dir = args.output_dir
	out_dir.mkdir(parents=True, exist_ok=True)
	dashboard = args.dashboard or out_dir / "1m_training_dashboard.png"

	phases = []
	offset = 0
	for phase_id, label, filename, lr_note, source_weight in PHASES:
		rows = read_log(RUN_OUTPUT / filename)
		if not rows:
			continue
		evals = [row for row in rows if is_eval(row)]
		for row in rows:
			row["_local_epoch"] = int(row["epoch"])
			row["_global_epoch"] = offset + int(row["epoch"])
		for row in evals:
			row["_global_epoch"] = offset + int(row["epoch"])
		phase = {
			"id": phase_id,
			"label": label,
			"filename": filename,
			"lr_note": lr_note,
			"source_weight": source_weight,
			"rows": rows,
			"evals": evals,
			"offset": offset,
			"elapsed_seconds": float(rows[-1].get("elapsed_seconds") or 0.0),
		}
		phases.append(phase)
		offset += len(rows)

	if not phases:
		raise SystemExit("没有找到任何 1M 训练日志")

	# ---- 所有评测点：机器可读 CSV ----
	evaluation_rows = []
	all_evals = []
	for phase in phases:
		for row in phase["evals"]:
			exact = int(float(row["test_exact"]))
			total = int(float(row["test_total"]))
			multi_correct = int(float(row["multistep_correct"]))
			multi_total = int(float(row["multistep_total"]))
			evaluation_rows.append({
				"phase": phase["id"],
				"phase_label": phase["label"],
				"local_epoch": row["_local_epoch"],
				"cumulative_epoch": row["_global_epoch"],
				"learning_rate": row["learning_rate"],
				"train_loss": row["train_loss"],
				"inactive_percent": row["inactive_percent"],
				"exact": exact,
				"total": total,
				"exact_percent": f"{pct(exact, total):.4f}",
				"two_number_plus": f"{row['plus_correct']}/{row['plus_total']}",
				"two_number_minus": f"{row['minus_correct']}/{row['minus_total']}",
				"two_number_multiply": f"{row['mul_correct']}/{row['mul_total']}",
				"multistep": f"{multi_correct}/{multi_total}",
				"multistep_percent": f"{pct(multi_correct, multi_total):.4f}",
			})
			all_evals.append({
				"phase": phase["id"],
				"label": phase["label"],
				"local_epoch": row["_local_epoch"],
				"global_epoch": row["_global_epoch"],
				"exact": exact,
				"total": total,
				"multi": multi_correct,
				"multi_total": multi_total,
			})
	eval_csv = out_dir / "1m_evaluation_summary.csv"
	with eval_csv.open("w", encoding="utf-8", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=list(evaluation_rows[0].keys()))
		writer.writeheader()
		writer.writerows(evaluation_rows)

	# ---- 阶段汇总 CSV ----
	run_rows = []
	for phase in phases:
		rows = phase["rows"]
		evals = phase["evals"]
		best = max(evals, key=lambda r: int(float(r["test_exact"]))) if evals else None
		run_rows.append({
			"phase": phase["id"],
			"description": phase["label"],
			"log_file": phase["filename"],
			"start_weight": phase["source_weight"],
			"lr": phase["lr_note"],
			"executed_epochs": len(rows),
			"evaluations": len(evals),
			"first_loss": rows[0]["train_loss"],
			"last_loss": rows[-1]["train_loss"],
			"best_exact": f"{best['test_exact']}/{best['test_total']}" if best else "",
			"best_local_epoch": best["_local_epoch"] if best else "",
			"best_percent": f"{pct(int(float(best['test_exact'])), int(float(best['test_total']))):.4f}" if best else "",
			"training_elapsed_hours": f"{phase['elapsed_seconds'] / 3600.0:.3f}",
		})
	run_csv = out_dir / "1m_run_summary.csv"
	with run_csv.open("w", encoding="utf-8", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=list(run_rows[0].keys()))
		writer.writeheader()
		writer.writerows(run_rows)

	# ---- 四面板可视化 ----
	plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold"})
	fig = plt.figure(figsize=(17.2, 11.6), dpi=165)
	grid = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.20)

	# 左上：第一阶段从零训练的曲线
	ax = fig.add_subplot(grid[0, 0])
	first = phases[0]
	first_epochs = [int(r["epoch"]) for r in first["evals"]]
	first_all = [pct(int(float(r["test_exact"])), int(float(r["test_total"]))) for r in first["evals"]]
	first_multi = [pct(int(float(r["multistep_correct"])), int(float(r["multistep_total"]))) for r in first["evals"]]
	ax.plot(first_epochs, first_all, "o-", color="#dc2626", linewidth=2.4, markersize=5, label="Overall held-out exact")
	ax.plot(first_epochs, first_multi, "v-", color="#0891b2", linewidth=2.0, markersize=4, label="Multi-step 3-5 operands")
	ax.set_xlabel("Epoch (first run, from scratch)")
	ax.set_ylabel("Held-out exact-match accuracy (%)")
	ax.set_ylim(20, 120)
	ax.grid(alpha=0.25)
	ax.set_title("Phase 1: 1M model learns from scratch on full multi-step data")
	for target in (5, 20, 50, 80, 100):
		row = next((r for r in first["evals"] if int(r["epoch"]) == target), None)
		if row is None:
			continue
		y = pct(int(float(row["test_exact"])), int(float(row["test_total"])))
		ax.annotate(
			f"e{target}: {int(float(row['test_exact']))}/{int(float(row['test_total']))}\n({y:.2f}%)",
			xy=(target, y),
			xytext=(0, 18 if target not in (5, 80, 100) else 24),
			textcoords="offset points",
			ha="center",
			fontsize=8,
			bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d1d5db", "alpha": 0.9},
		)
		ax.plot([target], [y], "o", color="#7f1d1d", markersize=5)
	ax.legend(loc="lower right", fontsize=8)

	# 右上：所有阶段的原始整题正确率与历史最佳
	ax = fig.add_subplot(grid[0, 1])
	for index, phase in enumerate(phases):
		xs = [r["_global_epoch"] for r in phase["evals"]]
		ys = [pct(int(float(r["test_exact"])), int(float(r["test_total"]))) for r in phase["evals"]]
		ax.plot(xs, ys, "o-", color=COLORS[index % len(COLORS)], linewidth=1.8, markersize=5, label=phase["label"])
	# 历史最佳阶梯线
	best_values = []
	running = 0.0
	for item in all_evals:
		running = max(running, pct(item["exact"], item["total"]))
		best_values.append(running)
	ax.step([item["global_epoch"] for item in all_evals], best_values, where="post", color="#111827", linewidth=1.4, linestyle="--", label="Best-so-far")
	overall_best = max(all_evals, key=lambda item: item["exact"])
	ax.scatter([overall_best["global_epoch"]], [pct(overall_best["exact"], overall_best["total"])], marker="*", s=170, color="#facc15", edgecolor="#111827", zorder=5)
	ax.annotate(
		f"Best raw {overall_best['exact']}/{overall_best['total']} = {pct(overall_best['exact'], overall_best['total']):.2f}%\n{overall_best['label']} (global epoch {overall_best['global_epoch']})",
		xy=(overall_best["global_epoch"], pct(overall_best["exact"], overall_best["total"])),
		xytext=(-10, -48),
		textcoords="offset points",
		ha="left",
		fontsize=8,
		bbox={"boxstyle": "round,pad=0.3", "fc": "#fef9c3", "ec": "#ca8a04"},
		arrowprops={"arrowstyle": "->", "color": "#111827"},
	)
	ax.set_xlabel("Cumulative trained epochs (phases are restarted from saved best snapshots)")
	ax.set_ylabel("Raw held-out exact-match accuracy (%)")
	ax.set_ylim(25, 102)
	ax.grid(alpha=0.25)
	ax.set_title("Every phase: raw accuracy and best-so-far")
	ax.legend(loc="lower right", fontsize=7)

	# 左下：所有阶段的训练损失（对数纵轴）
	ax = fig.add_subplot(grid[1, 0])
	for index, phase in enumerate(phases):
		xs = [row["_global_epoch"] for row in phase["rows"]]
		ys = [float(row["train_loss"]) for row in phase["rows"]]
		ax.plot(xs, ys, "-", color=COLORS[index % len(COLORS)], linewidth=1.8, label=phase["label"])
		ax.scatter([xs[-1]], [ys[-1]], color=COLORS[index % len(COLORS)], s=18, zorder=4)
	ax.set_yscale("log")
	ax.set_xlabel("Cumulative trained epochs")
	ax.set_ylabel("Training loss (token cross-entropy, log scale)")
	ax.grid(alpha=0.25, which="both")
	ax.set_title("Training loss across all phases (lower is better)")
	ax.legend(loc="upper right", fontsize=7)
	phase1_last = float(first["rows"][-1]["train_loss"])
	last_phase = phases[-1]
	last_loss = float(last_phase["rows"][-1]["train_loss"])
	ax.annotate(
		f"Phase 1 end: loss {phase1_last:.5f}\nLast phase end: loss {last_loss:.5f}",
		xy=(last_phase["rows"][-1]["_global_epoch"], last_loss),
		xytext=(0.34, 0.18),
		textcoords="axes fraction",
		fontsize=8,
		bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#d1d5db"},
	)

	# 右下：最终正式模型的分类正确率
	ax = fig.add_subplot(grid[1, 1])
	final_rows = read_log(RUN_OUTPUT / FINAL_LOG)
	final_row = next((row for row in final_rows if int(row["epoch"]) == FINAL_EPOCH), None)
	if final_row is None:
		raise SystemExit(f"缺少最终记录：{FINAL_LOG} epoch {FINAL_EPOCH}")
	categories = [
		("2-num +", "plus_correct", "plus_total"),
		("2-num -", "minus_correct", "minus_total"),
		("2-num *", "mul_correct", "mul_total"),
		("3-num", None, None),
		("4-num", None, None),
		("5-num", None, None),
		("All multi-step", "multistep_correct", "multistep_total"),
		("Overall", "test_exact", "test_total"),
	]
	labels, values, counts, colors = [], [], [], []
	for label, correct_key, total_key in categories:
		if correct_key is not None:
			correct = int(float(final_row[correct_key]))
			total = int(float(final_row[total_key]))
		else:
			correct, total = FINAL_BY_OPERANDS[label[0]]
		labels.append(label)
		values.append(pct(correct, total))
		counts.append(f"{correct}/{total}\n{values[-1]:.1f}%")
		colors.append("#16a34a" if correct == total else "#f59e0b")
	bars = ax.bar(range(len(labels)), values, color=colors, edgecolor="#374151", linewidth=0.6, width=0.68)
	ax.set_xticks(range(len(labels)), labels, rotation=18, ha="right")
	ax.set_ylim(0, 116)
	ax.set_ylabel("Held-out exact-match accuracy (%)")
	ax.axhline(100, color="#6b7280", linestyle=":", linewidth=1)
	ax.bar_label(bars, labels=counts, padding=4, fontsize=8)
	ax.grid(axis="y", alpha=0.25)
	ax.set_title("Final adopted model: accuracy by category (raw, no verifier)")
	ax.text(
		0.03,
		0.96,
		f"Final = phase 3, epoch 2\nRaw: {int(float(final_row['test_exact']))}/{int(float(final_row['test_total']))} = {pct(int(float(final_row['test_exact'])), int(float(final_row['test_total']))):.2f}%\nVerified: {FINAL_VERIFIED}\nRemaining raw errors: 9 (4-num: 3, 5-num: 6)",
		transform=ax.transAxes,
		va="top",
		ha="left",
		fontsize=8,
		bbox={"boxstyle": "round,pad=0.35", "fc": "#f8fafc", "ec": "#94a3b8"},
	)

	fig.suptitle("1M-parameter decoder Transformer trained in pure C  |  1,010,304 parameters  |  d_model 128, 5 layers, 8 heads, d_ff 512", fontsize=15)
	fig.subplots_adjust(top=0.925, bottom=0.075, left=0.065, right=0.985)
	fig.savefig(dashboard, bbox_inches="tight")
	plt.close(fig)

	# ---- 控制台摘要 ----
	total_epochs = sum(len(phase["rows"]) for phase in phases)
	total_hours = sum(phase["elapsed_seconds"] for phase in phases) / 3600.0
	print(f"已写出 {dashboard}")
	print(f"已写出 {eval_csv}")
	print(f"已写出 {run_csv}")
	print(f"阶段数={len(phases)}，执行轮数合计={total_epochs}，日志累计训练耗时={total_hours:.2f} 小时")
	for row in run_rows:
		print(
			f"Phase {row['phase']}: {row['description']} | epochs {row['executed_epochs']} | "
			f"best {row['best_exact']} @ local epoch {row['best_local_epoch']} | loss {row['first_loss']} -> {row['last_loss']}"
		)


if __name__ == "__main__":
	main()
