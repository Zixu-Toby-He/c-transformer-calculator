# 预测应用：入口 main.c + 公共静态库；模型放在 resources，运行文件在 run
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

.PHONY: all run test clean distclean

all: run/main.exe $(LIB_RUN)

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

# 在 run 目录运行，默认模型路径是 ../resources/model.bin
run: all
	cd run && main.exe

build/test_predictor.o: source/tests/test_predictor.c $(COMMON_HEADERS)
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/tests/test_predictor.c -o build/test_predictor.o

test_exe/test_predictor.exe: build/test_predictor.o $(LIB_SRC)
	if not exist test_exe mkdir test_exe
	$(CC) $(CFLAGS) $(OPENMP) build/test_predictor.o $(LIB_SRC) $(LDLIBS) -o test_exe/test_predictor.exe

test: test_exe/test_predictor.exe
	test_exe\test_predictor.exe

clean:
	if exist build rmdir /S /Q build
	if exist test_exe rmdir /S /Q test_exe
	if exist run\main.exe del /Q run\main.exe
	if exist run\transformer_lib.lib del /Q run\transformer_lib.lib

# 谨慎使用：连预测模型的运行副本也没有了，但 resources 中的模型仍保留
distclean: clean
	if exist run rmdir /S /Q run
