# 新分层结构入口（Windows + MinGW 使用 mingw32-make）
# common_lib 编译 Windows 静态库 transformer_lib.lib；两个 apps 只包含 main.c 与自己的资源/测试。
#   mingw32-make            构建公共库、两个应用、测试和静态库运行副本
#   mingw32-make test       运行公共库与应用的全部 C 自检
#   mingw32-make train      1M 模型在完整扩展数据上训练，输出到 apps/training/run/output
#   mingw32-make move       把训练输出模型复制到 apps/predicting/resources
#   mingw32-make run        在 apps/predicting/run 启动预测程序
#   mingw32-make data       用 Python 重建扩展数据集（数据已随仓库提供，可选）
#   mingw32-make docs       用 XeLaTeX 编译 docs/*.tex 为 PDF 文档

.PHONY: all build data train move test run clean distclean evaluate evaluate-verified plot monitor wait-eval visualize-1m docs

all: build

build:
	$(MAKE) -C common_lib all
	$(MAKE) -C apps all

data:
	$(MAKE) -C apps/training data

train: build
	$(MAKE) -C apps/training train

move:
	if not exist apps\predicting\resources mkdir apps\predicting\resources
	copy /Y apps\training\run\output\model.bin apps\predicting\resources\model.bin

test:
	$(MAKE) -C common_lib test
	$(MAKE) -C apps test

run: build
	$(MAKE) -C apps/predicting run

evaluate:
	$(MAKE) -C apps/training evaluate

evaluate-verified:
	$(MAKE) -C apps/training evaluate-verified

plot:
	$(MAKE) -C apps/training plot

monitor:
	$(MAKE) -C apps/training monitor

wait-eval:
	$(MAKE) -C apps/training wait-eval

visualize-1m:
	$(MAKE) -C apps/training visualize-1m

docs:
	$(MAKE) -C docs all

clean:
	$(MAKE) -C common_lib clean
	$(MAKE) -C apps clean

# 谨慎使用：还会删除 apps/*/run；训练产物在 apps/predicting/resources 中的副本不受影响
distclean: clean
	$(MAKE) -C apps distclean
