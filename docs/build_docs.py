#!/usr/bin/env python3
"""用 TeX Live 的 latexmk + XeLaTeX 编译 docs/note 下的单一合集文档。

MinGW make 传入中文命令行参数时会经过错误的 ANSI 代码页，因此由 Python
入口处理 Unicode 文件名，make 只传 ASCII 的子命令名。
"""

import shutil
import subprocess
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
NOTE_DIR = DOCS_DIR / "note"
DOCUMENT = "Transformer计算器文档"
CLEAN_PATTERNS = ("*.aux", "*.log", "*.out", "*.toc", "*.xdv", "*.fls", "*.fdb_latexmk", "*.synctex.gz", "*.synctex(busy)")


def compile_document():
	"""调用 latexmk，让它自动决定 XeLaTeX 需要运行几遍。"""
	latexmk = shutil.which("latexmk")
	if latexmk is None:
		raise SystemExit("未找到 latexmk；请确认 TeX Live 的 bin 目录在 PATH 中")
	print(f"[docs] 编译 {DOCUMENT}.tex ...", flush=True)
	command = [
		latexmk, "-g", "-xelatex", "-interaction=nonstopmode",
		"-halt-on-error", "-file-line-error", f"{DOCUMENT}.tex",
	]
	result = subprocess.run(command, cwd=NOTE_DIR)
	if result.returncode != 0:
		raise SystemExit(f"{DOCUMENT}.tex 编译失败，退出码 {result.returncode}")
	print(f"[docs] 已生成 docs/note/{DOCUMENT}.pdf")


def clean():
	"""只清理 LaTeX 中间文件，保留 .tex 与可直接阅读的 PDF。"""
	removed = 0
	for pattern in CLEAN_PATTERNS:
		for path in NOTE_DIR.glob(pattern):
			path.unlink()
			removed += 1
	print(f"[docs] 已清理 {removed} 个编译中间文件")


def main():
	arguments = sys.argv[1:] or ["all"]
	if "clean" in arguments:
		clean()
		return
	if arguments != ["all"]:
		raise SystemExit("用法：python docs/build_docs.py [all|clean]")
	compile_document()


if __name__ == "__main__":
	main()
