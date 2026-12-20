# 公共库：tokenizer + 模型 + predictor + trainer + 公共测试
CC := gcc
AR := ar
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -march=native -ffast-math
OPENMP ?= -fopenmp
LDLIBS ?= -lm

INCLUDES := -Isource/token_str/include -Isource/transformer/include -Isource/predictor/include -Isource/trainer/include
LIB := result/transformer_lib.lib
LIB_OBJECTS := build/tokenizer.o build/transformer.o build/predictor.o build/trainer.o

.PHONY: all test clean

all: $(LIB)

$(LIB): $(LIB_OBJECTS)
	if not exist result mkdir result
	$(AR) rcs $(LIB) $(LIB_OBJECTS)

build/tokenizer.o: source/token_str/src/tokenizer.c source/token_str/include/tokenizer.h
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/token_str/src/tokenizer.c -o build/tokenizer.o

build/transformer.o: source/transformer/src/transformer.c source/transformer/include/transformer.h source/token_str/include/tokenizer.h
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/transformer/src/transformer.c -o build/transformer.o

build/predictor.o: source/predictor/src/predictor.c source/predictor/include/predictor.h source/transformer/include/transformer.h source/token_str/include/tokenizer.h
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/predictor/src/predictor.c -o build/predictor.o

build/trainer.o: source/trainer/src/trainer.c source/trainer/include/trainer.h source/transformer/include/transformer.h source/token_str/include/tokenizer.h
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/trainer/src/trainer.c -o build/trainer.o

# 公共测试：tokenizer 边界 + 反向传播有限差分（含后续可选的激活函数）
build/test_tokenizer.o: source/tests/test_tokenizer.c source/token_str/include/tokenizer.h
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/tests/test_tokenizer.c -o build/test_tokenizer.o

build/test_gradient.o: source/tests/test_gradient.c source/trainer/include/trainer.h source/transformer/include/transformer.h
	if not exist build mkdir build
	$(CC) $(CFLAGS) $(OPENMP) $(INCLUDES) -c source/tests/test_gradient.c -o build/test_gradient.o

test_exe/test_tokenizer.exe: build/test_tokenizer.o $(LIB)
	if not exist test_exe mkdir test_exe
	$(CC) $(CFLAGS) $(OPENMP) build/test_tokenizer.o $(LIB) $(LDLIBS) -o test_exe/test_tokenizer.exe

test_exe/test_gradient.exe: build/test_gradient.o $(LIB)
	if not exist test_exe mkdir test_exe
	$(CC) $(CFLAGS) $(OPENMP) build/test_gradient.o $(LIB) $(LDLIBS) -o test_exe/test_gradient.exe

test: test_exe/test_tokenizer.exe test_exe/test_gradient.exe
	test_exe\test_tokenizer.exe
	test_exe\test_gradient.exe

clean:
	if exist build rmdir /S /Q build
	if exist test_exe rmdir /S /Q test_exe
	if exist result rmdir /S /Q result
