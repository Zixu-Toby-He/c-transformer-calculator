# 应用层总入口：统一管理 training 与 predicting 两个子应用
# 公共库位于 ../common_lib，由各子 Makefile 在需要时自动构建。

.PHONY: all training predicting test clean distclean

all: training predicting

training:
	$(MAKE) -C training all

predicting:
	$(MAKE) -C predicting all

test:
	$(MAKE) -C training test
	$(MAKE) -C predicting test

clean:
	$(MAKE) -C training clean
	$(MAKE) -C predicting clean

# 谨慎使用：会删除各应用的 run 目录（包括训练输出）；apps/predicting/resources 中的模型不受影响
distclean:
	$(MAKE) -C training distclean
	$(MAKE) -C predicting distclean
