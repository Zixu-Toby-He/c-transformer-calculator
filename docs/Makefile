# 用 TeX Live (latexmk + XeLaTeX) 从 .tex 源文件生成可直接阅读的 PDF。
# 在项目根目录运行：mingw32-make docs
# MinGW make 对 Unicode 文件名的直接目标支持不稳定，所以统一通过 Python 入口
# 调用 latexmk；所有中文文件名都在 Python 内以真正的 Unicode 字符串处理。
PYTHON ?= python

.PHONY: all clean
all:
	$(PYTHON) build_docs.py all

clean:
	$(PYTHON) build_docs.py clean
