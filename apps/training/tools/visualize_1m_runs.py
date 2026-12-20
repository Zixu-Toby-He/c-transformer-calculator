#!/usr/bin/env python3
"""从 docs/实验数据/1m_training_log.csv 生成 1M 训练总览与汇总 CSV。

合并日志每行包含 phase、phase_epoch、cumulative_epoch、start_from、planned_epochs、
phase_max_lr、train_loss、learning_rate、softplus_beta、phase_elapsed_seconds、
inactive_percent 以及留出评测各列。评测汇总与阶段汇总写回 docs/实验数据/，
四面板图写入 docs/note/figs/1m_training_dashboard.png。
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "docs" / "实验数据"
FIG_DIR = ROOT / "docs" / "note" / "figs"
DEFAULT_DATA = DATA_DIR / "1m_training_log.csv"

# 图例名沿用训练阶段说明；原始数值与阶段配置全部来自合并日志本身。
PHASE_META = {
	"1": {"label": "Phase 1: from scratch"},
	"2": {"label": "Phase 2: resume, 10 epochs"},
	"3": {"label": "Phase 3: gentle refine, 3 epochs"},
	"4": {"label": "Phase 4: refine, 24 epochs"},
	"5": {"label": "Phase 5: refine, 3 epochs"},
}
FINAL_PHASE = "3"
FINAL_EPOCH = 2
# 正式权重的独立完整复核细项（训练 CSV 只记录多步总数，不记录 3/4/5 数拆分）
FINAL_BY_OPERANDS = {"3": [41, 41], "4": [67, 70], "5": [66, 72]}
FINAL_VERIFIED = "243/243 = 100%"

COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626"]


def read_log(path: Path):
	if not path.exists():
		raise SystemExit(f"缺少合并训练日志：{path}")
	with path.open(encoding="utf-8", newline="") as handle:
		rows = list(csv.DictReader(handle))
	required = {"phase", "phase_epoch", "cumulative_epoch", "train_loss"}
	if not rows or not required.issubset(rows[0]):
		raise SystemExit(f"训练日志缺少合并字段：{path}")
	return rows


def is_eval(row):
	return str(row.get("test_total", "")).strip() != ""


def pct(correct, total):
	return 100.0 * correct / max(1, total)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
	parser.add_argument("--data-out", type=Path, default=DATA_DIR)
	parser.add_argument("--dashboard", type=Path, default=FIG_DIR / "1m_training_dashboard.png")
	args = parser.parse_args()
	args.data_out.mkdir(parents=True, exist_ok=True)
	args.dashboard.parent.mkdir(parents=True, exist_ok=True)

	rows = read_log(args.data)
	phase_ids = sorted({str(row["phase"]) for row in rows})
	phases = []
	for phase_id in phase_ids:
		phase_rows = [row for row in rows if str(row["phase"]) == phase_id]
		evals = [row for row in phase_rows if is_eval(row)]
		for row in phase_rows:
			row["_local_epoch"] = int(row["phase_epoch"])
			row["_global_epoch"] = int(row["cumulative_epoch"])
			row["_label"] = PHASE_META.get(phase_id, {}).get("label", f"Phase {phase_id}")
		phases.append({
			"id": phase_id,
			"label": phase_rows[0]["_label"],
			"rows": phase_rows,
			"evals": evals,
			"source_weight": phase_rows[0]["start_from"],
			"lr_note": f"max_lr {float(phase_rows[0]['phase_max_lr']):.10g}",
			"elapsed_seconds": max(float(row["phase_elapsed_seconds"]) for row in phase_rows),
		})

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
	eval_csv = args.data_out / "1m_evaluation_summary.csv"
	with eval_csv.open("w", encoding="utf-8", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=list(evaluation_rows[0].keys()))
		writer.writeheader()
		writer.writerows(evaluation_rows)

	# ---- 阶段汇总 CSV ----
	run_rows = []
	for phase in phases:
		phase_rows = phase["rows"]
		evals = phase["evals"]
		best = max(evals, key=lambda r: int(float(r["test_exact"]))) if evals else None
		run_rows.append({
			"phase": phase["id"],
			"description": phase["label"],
			"log_file": "1m_training_log.csv",
			"start_weight": phase["source_weight"],
			"lr": phase["lr_note"],
			"executed_epochs": len(phase_rows),
			"evaluations": len(evals),
			"first_loss": phase_rows[0]["train_loss"],
			"last_loss": phase_rows[-1]["train_loss"],
			"best_exact": f"{best['test_exact']}/{best['test_total']}" if best else "",
			"best_local_epoch": best["_local_epoch"] if best else "",
			"best_percent": f"{pct(int(float(best['test_exact'])), int(float(best['test_total']))):.4f}" if best else "",
			"training_elapsed_hours": f"{phase['elapsed_seconds'] / 3600.0:.3f}",
		})
	run_csv = args.data_out / "1m_run_summary.csv"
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
	first_epochs = [r["_local_epoch"] for r in first["evals"]]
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
		row = next((r for r in first["evals"] if r["_local_epoch"] == target), None)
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
	final_row = next(
		(row for row in rows if str(row["phase"]) == FINAL_PHASE and int(row["phase_epoch"]) == FINAL_EPOCH),
		None,
	)
	if final_row is None:
		raise SystemExit(f"缺少最终记录：phase {FINAL_PHASE} epoch {FINAL_EPOCH}")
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
	fig.savefig(args.dashboard, bbox_inches="tight")
	plt.close(fig)

	# ---- 控制台摘要 ----
	total_epochs = sum(len(phase["rows"]) for phase in phases)
	total_hours = sum(phase["elapsed_seconds"] for phase in phases) / 3600.0
	print(f"已写出 {args.dashboard}")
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
