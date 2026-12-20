#include <stdio.h>
#include <string.h>
#include "trainer.h"

static int failures = 0;

static void expect(int condition, const char* message)
{
	if (!condition)
	{
		fprintf(stderr, "失败：%s\n", message);
		failures++;
	}
}

int main(void)
{
	train_config_t config;
	trainer_config_default(&config);
	expect(config.dataset_path != NULL && strcmp(config.dataset_path, "input/stage0_onedigit_threes.txt") == 0,
		"训练入口在 apps/training/run 下运行时，默认数据应位于 input/stage0_onedigit_threes.txt");
	expect(config.model_path != NULL && strcmp(config.model_path, "output/model.bin") == 0,
		"训练输出应写入 run/output/model.bin");
	expect(config.log_path != NULL && strcmp(config.log_path, "output/training_log.csv") == 0,
		"训练日志应写入 run/output/training_log.csv");
	expect(config.epochs == 80 && config.holdout_modulus == 100,
		"默认训练轮数和留出模数应保持为课程阶段 B 的配置");
	expect(config.activation == -1 && config.softplus_beta_start < 0.0f
		&& config.softplus_beta_end == 32.0f,
		"默认激活应自动选择（从头 ReLU、续训继承）；Softplus 默认退火到 beta=32");
	expect(TRANSFORMER_MAX_SEQ_LEN >= 84, "序列上限必须容纳 84 个 token 的五数推理链");
	expect(TRANSFORMER_PARAMETER_COUNT > 0, "模型至少应有一组可训练参数");
	if (failures == 0)
	{
		printf("training 配置自检通过：run/input 与 run/output 路径、默认训练配置均正确。\n");
	}
	return failures == 0 ? 0 : 1;
}
