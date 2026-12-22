# 训练应用：只包含入口 main.c，算法和模型均来自 common_lib/result/transformer_lib.lib
CC := gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -march=native -ffast-math
OPENMP ?= -fopenmp
LDLIBS ?= -lm

COMMON := ../../common_lib
LIB_SRC := $(COMMON)/result/transformer_lib.lib
LIB_RUN := run/transformer_lib.lib
INCLUDES := -I$(COMMON)/source/token_str/include -I$(COMMON)/source/transformer/include -I$(COMMON)/source/predictor/include -I$(COMMON)/source/trainer/include
COMMON_SOURCES := $(wildcard $(COMMON)/source/token_str/src/*.c $(COMMON)/source/transformer/src/*.c $(COMMON)/source/predictor/src/*.c $(COMMON)/source/trainer/src/*.c)
COMMON_HEADERS := $(wildcard $(COMMON)/source/token_str/include/*.h $(COMMON)/source/transformer/include/*.h $(COMMON)/source/predictor/include/*.h $(COMMON)/source/trainer/include/*.h)

TRAIN_ARGS ?= --epochs 120 --batch 128 --lr 0.002 --weight-decay 0.01 --holdout-mod 500 --eval-every 5 --seed 2026
PYTHON ?= python
EVAL_MODEL ?= $(abspath ../predicting/resources/model.bin)

INPUT_DATA := run/input/dataset.txt run/input/expanded_dataset.txt run/input/stage0_onedigit_threes.txt

.PHONY: all train test clean distclean data evaluate evaluate-course evaluate-verified plot tools-check prototype monitor wait-eval output-dir visualize-1m visualize-embeddings

all: output-dir $(INPUT_DATA) run/main.exe $(LIB_RUN)

output-dir:
	if not exist run\output mkdir run\output

$(LIB_SRC): $(COMMON_SOURCES) $(COMMON_HEADERS) $(COMMON)/Makefile
	$(MAKE) -C $(COMMON) all

$(LIB_RUN): $(LIB_SRC)
	if not exist run mkdir run
	copy /Y $(subst /,\,$(LIB_SRC)) $(subst /,\,$(LIB_RUN))

build/main.o: source/main/main.c $(COMMON_HEADERS) $(LIB_SRC)
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/main/main.c -o build/main.o

run/main.exe: build/main.o $(LIB_SRC)
	if not exist run mkdir run
	$(CC) $(CFLAGS) $(OPENMP) build/main.o $(LIB_SRC) $(LDLIBS) -o run/main.exe

# 资源目录只保留下发数据；运行时把“预处理后的数据”复制到 run/input
run/input/dataset.txt: resources/dataset.txt
	if not exist run\input mkdir run\input
	copy /Y resources\dataset.txt run\input\dataset.txt

run/input/expanded_dataset.txt: resources/expanded_dataset.txt
	if not exist run\input mkdir run\input
	copy /Y resources\expanded_dataset.txt run\input\expanded_dataset.txt

run/input/stage0_onedigit_threes.txt: resources/stage0_onedigit_threes.txt
	if not exist run\input mkdir run\input
	copy /Y resources\stage0_onedigit_threes.txt run\input\stage0_onedigit_threes.txt

# 默认 1M 模型在完整扩展多步数据上训练；--best-model 保留留出正确率最高的一次评测快照。
# 训练结束（或手动停止）后把 best_model.bin 覆盖为最终 model.bin；运行中的日志与快照留在被忽略的 run/output。
# 已有实验的数据另存于 docs/实验数据/，不在代码目录中自动归档。
train: all
	cd run && main.exe --data input/expanded_dataset.txt --model output/model.bin --log output/training_log.csv --best-model output/best_model.bin $(TRAIN_ARGS)
	if exist run\output\best_model.bin copy /Y run\output\best_model.bin run\output\model.bin
	if exist run\output\best_model.bin del /Q run\output\best_model.bin

# Python 工具统一放在本应用的 tools/ 下，由这里组织调用
data:
	$(PYTHON) tools\generate_dataset.py --original resources\dataset.txt --output resources\expanded_dataset.txt --three 20000 --four 30000 --five 30000 --seed 2026
	$(PYTHON) tools\generate_dataset.py --original resources\dataset.txt --output resources\stage0_onedigit_threes.txt --three 8999 --four 0 --five 0 --max-operand 9 --seed 2026

# 独立复核：默认只测试原始 Transformer，不会把校验修正算进模型成绩
evaluate:
	$(PYTHON) tools\evaluate_predictions.py --model "$(EVAL_MODEL)" --data resources\expanded_dataset.txt --split-modulus 500 --set test --list-errors 5

evaluate-course:
	$(PYTHON) tools\evaluate_predictions.py --model "$(EVAL_MODEL)" --data resources\stage0_onedigit_threes.txt --split-modulus 100 --set test --list-errors 5

evaluate-verified:
	$(PYTHON) tools\evaluate_predictions.py --model "$(EVAL_MODEL)" --data resources\expanded_dataset.txt --split-modulus 500 --set test --verified --list-errors 0

# 从 docs/实验数据/1m_training_log.csv 的 phase=1 生成 docs/note/figs/training_curve.png
plot:
	$(PYTHON) tools\plot_training.py --phase 1

tools-check:
	$(PYTHON) -m py_compile tools\generate_dataset.py tools\evaluate_predictions.py tools\plot_training.py tools\prototype.py tools\monitor_training.py tools\merge_training_logs.py tools\visualize_1m_runs.py tools\visualize_token_embeddings.py

prototype:
	$(PYTHON) tools\prototype.py --epochs 20

# 查看训练日志快照；wait-eval 等到 CSV 中出现下一条评测记录才返回
monitor:
	$(PYTHON) tools\monitor_training.py

wait-eval:
	$(PYTHON) tools\monitor_training.py --wait-new-eval

# 汇总 1M 模型以来的全部阶段：四面板总览图 + 评测/阶段 CSV
visualize-1m:
	$(PYTHON) tools\visualize_1m_runs.py

# 读取最终权重中的 token_embedding，生成 docs/note/figs/token_embeddings.png
visualize-embeddings:
	$(PYTHON) tools\visualize_token_embeddings.py

# 训练应用自检：检查公共常量与训练默认配置
build/test_training_config.o: source/tests/test_training_config.c $(COMMON_HEADERS)
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/tests/test_training_config.c -o build/test_training_config.o

test_exe/test_training_config.exe: build/test_training_config.o $(LIB_SRC)
	if not exist test_exe mkdir test_exe
	$(CC) $(CFLAGS) $(OPENMP) build/test_training_config.o $(LIB_SRC) $(LDLIBS) -o test_exe/test_training_config.exe

test: test_exe/test_training_config.exe
	test_exe\test_training_config.exe

clean:
	if exist build rmdir /S /Q build
	if exist test_exe rmdir /S /Q test_exe
	if exist run\main.exe del /Q run\main.exe
	if exist run\transformer_lib.lib del /Q run\transformer_lib.lib

# 谨慎使用：连训练输出 run/output 也删除
distclean: clean
	if exist run rmdir /S /Q run
