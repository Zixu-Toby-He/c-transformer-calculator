#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "trainer.h"

static void print_usage(const char* program)
{
	printf("用法：%s [选项]\n", program);
	printf("  --data PATH           数据集路径（默认 input/stage0_onedigit_threes.txt）\n");
	printf("  --model PATH          输出模型路径（默认 output/model.bin）\n");
	printf("  --log PATH            训练日志路径（默认 output/training_log.csv）\n");
	printf("  --best-model PATH     可选：留出整题正确率创新高时保存最佳权重\n");
	printf("  --init-model PATH     从已有模型权重继续训练（默认不加载、从头训练）\n");
	printf("  --activation NAME     前馈激活：relu 或 softplus（默认续训继承，否则 relu）\n");
	printf("  --softplus-beta-start F  Softplus 起始 beta（默认 1；续训时默认继承最终 beta）\n");
	printf("  --softplus-beta-end F    Softplus 最终 beta（默认 32；几何退火）\n");
	printf("  --epochs N            训练轮数（默认 80）\n");
	printf("  --batch N             batch 大小（默认 128）\n");
	printf("  --lr F                OneCycle 最大学习率（默认 0.001）\n");
	printf("  --weight-decay F      AdamW 权重衰减（默认 0.01）\n");
	printf("  --holdout-mod N       每 N 道题留出 1 道作测试集（默认 100）\n");
	printf("  --eval-every N        每 N 轮评测一次（默认 10）\n");
	printf("  --threads N           CPU 线程数，0 表示自动（默认 0）\n");
	printf("  --seed N              随机种子（默认 2026）\n");
	printf("  --help                显示本帮助\n");
}

// 解析十进制整数并检查是否整串都被消费
static int parse_int(const char* text, int* output)
{
	char* end = NULL;
	long value = strtol(text, &end, 10);
	if (text == end || end == NULL || *end != '\0' || value < -2147483647L || value > 2147483647L)
	{
		return 0;
	}
	*output = (int)value;
	return 1;
}

// 解析小数参数（学习率、权重衰减）
static int parse_float(const char* text, float* output)
{
	char* end = NULL;
	double value = strtod(text, &end);
	if (text == end || end == NULL || *end != '\0')
	{
		return 0;
	}
	*output = (float)value;
	return 1;
}

int main(int argc, char** argv)
{
#ifdef _WIN32
	SetConsoleOutputCP(CP_UTF8);
#endif
	train_config_t config;
	trainer_config_default(&config);

	for (int i = 1; i < argc; i++)
	{
		const char* argument = argv[i];
		if (strcmp(argument, "--help") == 0 || strcmp(argument, "-h") == 0)
		{
			print_usage(argv[0]);
			return 0;
		}
		// 除帮助外，每个选项都需要一个值
		if (i + 1 >= argc)
		{
			fprintf(stderr, "选项 %s 缺少参数。\n", argument);
			return 2;
		}
		const char* value = argv[++i];
		int ok = 1;
		if (strcmp(argument, "--data") == 0)
		{
			config.dataset_path = value;
		}
		else if (strcmp(argument, "--model") == 0)
		{
			config.model_path = value;
		}
		else if (strcmp(argument, "--log") == 0)
		{
			config.log_path = value;
		}
		else if (strcmp(argument, "--best-model") == 0)
		{
			config.best_model_path = value;
		}
		else if (strcmp(argument, "--init-model") == 0)
		{
			config.init_model_path = value;
		}
		else if (strcmp(argument, "--activation") == 0)
		{
			if (strcmp(value, "relu") == 0)
			{
				config.activation = TRANSFORMER_ACTIVATION_RELU;
			}
			else if (strcmp(value, "softplus") == 0)
			{
				config.activation = TRANSFORMER_ACTIVATION_SOFTPLUS;
			}
			else
			{
				fprintf(stderr, "--activation 只能是 relu 或 softplus：%s\n", value);
				return 2;
			}
		}
		else if (strcmp(argument, "--softplus-beta-start") == 0)
		{
			ok = parse_float(value, &config.softplus_beta_start);
		}
		else if (strcmp(argument, "--softplus-beta-end") == 0)
		{
			ok = parse_float(value, &config.softplus_beta_end);
		}
		else if (strcmp(argument, "--epochs") == 0)
		{
			ok = parse_int(value, &config.epochs);
		}
		else if (strcmp(argument, "--batch") == 0)
		{
			ok = parse_int(value, &config.batch_size);
		}
		else if (strcmp(argument, "--lr") == 0)
		{
			ok = parse_float(value, &config.learning_rate);
		}
		else if (strcmp(argument, "--weight-decay") == 0)
		{
			ok = parse_float(value, &config.weight_decay);
		}
		else if (strcmp(argument, "--holdout-mod") == 0 || strcmp(argument, "--holdout-modulus") == 0)
		{
			ok = parse_int(value, &config.holdout_modulus);
		}
		else if (strcmp(argument, "--eval-every") == 0)
		{
			ok = parse_int(value, &config.eval_every);
		}
		else if (strcmp(argument, "--threads") == 0)
		{
			ok = parse_int(value, &config.threads);
		}
		else if (strcmp(argument, "--seed") == 0)
		{
			unsigned long seed = strtoul(value, NULL, 10);
			config.seed = (uint32_t)seed;
		}
		else
		{
			fprintf(stderr, "未知选项：%s\n", argument);
			print_usage(argv[0]);
			return 2;
		}
		if (!ok)
		{
			fprintf(stderr, "选项 %s 的参数无法解析：%s\n", argument, value);
			return 2;
		}
	}

	printf("=== Transformer 小型计算器：训练端 ===\n");
	int result = trainer_run(&config);
	if (result == 0)
	{
		printf("提示：回到项目根目录运行 `mingw32-make move`，把模型复制给预测端。\n");
	}
	return result;
}
