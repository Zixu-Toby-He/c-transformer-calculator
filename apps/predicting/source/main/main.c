#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "predictor.h"

typedef enum
{
	UI_ACTION_RUN = 0,
	UI_ACTION_EXIT = 1,
}
ui_action_t;

// 忽略大小写比较两个字符串，用于 exit / quit 命令
static int equals_ignore_case(const char* left, const char* right)
{
	while (*left != '\0' && *right != '\0')
	{
		if (tolower((unsigned char)*left) != tolower((unsigned char)*right))
		{
			return 0;
		}
		left++;
		right++;
	}
	return *left == '\0' && *right == '\0';
}

// 初始化控制台（Windows 下切换成 UTF-8 输出）
static void ui_init(void)
{
#ifdef _WIN32
	SetConsoleOutputCP(CP_UTF8);
	SetConsoleCP(CP_UTF8);
#endif
}

// 读取一行用户输入；exit/quit 或 EOF 返回退出
static ui_action_t ui_get_input(char* input)
{
	input[0] = '\0';
	if (fgets(input, 256, stdin) == NULL)
	{
		return UI_ACTION_EXIT;
	}
	size_t length = strlen(input);
	// 若一行超过缓冲区，丢弃余下字符，避免它们被当成下一条输入
	if (length > 0 && input[length - 1] != '\n' && !feof(stdin))
	{
		int c = 0;
		while ((c = getchar()) != '\n' && c != EOF)
		{
		}
	}
	while (length > 0 && (input[length - 1] == '\n' || input[length - 1] == '\r'))
	{
		input[--length] = '\0';
	}
	// 某些管道（例如 Windows PowerShell）会在第一行前面加 UTF-8 BOM
	if (length >= 3 && (unsigned char)input[0] == 0xEF
		&& (unsigned char)input[1] == 0xBB && (unsigned char)input[2] == 0xBF)
	{
		memmove(input, input + 3, length - 2);
		length -= 3;
	}
	// 命令比较前去掉首尾空白，兼容 "exit " / "  quit" 这类输入
	char* command = input;
	while (*command != '\0' && isspace((unsigned char)*command))
	{
		command++;
	}
	size_t command_length = strlen(command);
	while (command_length > 0 && isspace((unsigned char)command[command_length - 1]))
	{
		command[--command_length] = '\0';
	}
	if (equals_ignore_case(command, "exit") || equals_ignore_case(command, "quit"))
	{
		return UI_ACTION_EXIT;
	}
	return UI_ACTION_RUN;
}

/*
 * 数据格式保证 $ 后紧跟最终答案并接着 !。
 * 这里只负责按分隔符提取并检查它确实是一个不超过五位的整数；
 * 这不会修改模型输出，也不参与生成，只是把界面信息显示出来。
 */
static int extract_answer(const prediction_t* prediction, char* answer, size_t capacity)
{
	if (!prediction->reached_end || prediction->length == 0
		|| prediction->tokens[prediction->length - 1] != TOKEN_END)
	{
		return 0;
	}
	size_t dollar = 0;
	while (dollar < prediction->length && prediction->tokens[dollar] != TOKEN_THINK_CLOSE)
	{
		dollar++;
	}
	if (dollar + 1 >= prediction->length)
	{
		return 0;
	}
	char decoded[64];
	tokenizer_success_code_t code = tokenizer_decode_tokens(
		&prediction->tokens[dollar + 1],
		prediction->length - dollar - 1,
		decoded,
		sizeof(decoded)
	);
	if (code != TOKENIZER_SUCCESS || decoded[0] == '\0')
	{
		return 0;
	}

	// 最终答案只能由可选负号和一至五位数字组成
	size_t start = decoded[0] == '-' ? 1 : 0;
	if (decoded[start] == '\0')
	{
		return 0;
	}
	int digits = 0;
	for (size_t i = start; decoded[i] != '\0'; i++)
	{
		if (!isdigit((unsigned char)decoded[i]))
		{
			return 0;
		}
		digits++;
	}
	if (digits < 1 || digits > 5 || strlen(decoded) + 1 > capacity)
	{
		return 0;
	}
	memcpy(answer, decoded, strlen(decoded) + 1);
	return 1;
}

// 把续写 token 解码成展示文本，并在成功结束时补回训练数据中的 !
static int decode_continuation(const prediction_t* prediction, char* out, size_t capacity)
{
	tokenizer_success_code_t code = tokenizer_decode_tokens(
		prediction->tokens,
		prediction->length,
		out,
		capacity
	);
	if (code != TOKENIZER_SUCCESS)
	{
		return 0;
	}
	if (prediction->reached_end)
	{
		size_t used = strlen(out);
		if (used + 3 < capacity)
		{
			memcpy(out + used, " !", 3);
		}
	}
	return 1;
}

// 两条续写是否逐 token 完全一致（长度、结束符与内容都要相同）
static int predictions_equal(const prediction_t* left, const prediction_t* right)
{
	return left->reached_end == right->reached_end
		&& left->length == right->length
		&& memcmp(left->tokens, right->tokens, left->length * sizeof(token_t)) == 0;
}

// 显示模型输入、原始续写和最终答案；可选地对比精确算术链并明确标注修正
static int ui_show_prediction(
	const char* expression,
	const prediction_t* model_prediction,
	const prediction_t* exact_prediction,
	int use_verification,
	int verbose
)
{
	char model_answer[32] = "";
	char exact_answer[32] = "";
	int model_valid = extract_answer(model_prediction, model_answer, sizeof(model_answer));
	int exact_valid = exact_prediction != NULL
		&& extract_answer(exact_prediction, exact_answer, sizeof(exact_answer));
	if (use_verification && !exact_valid)
	{
		printf("内部错误：精确校验链不完整。\n");
		return 0;
	}

	// 单次模式：默认使用校验后的正确答案；--no-verify 时展示原始模型答案
	if (!verbose)
	{
		if (use_verification)
		{
			printf("%s = %s\n", expression, exact_answer);
			return 1;
		}
		if (model_valid)
		{
			printf("%s = %s\n", expression, model_answer);
			return 1;
		}
		printf("%s -> [模型没有生成完整的答案]\n", expression);
		return 0;
	}

	char model_input[192];
	snprintf(model_input, sizeof(model_input), "# %s = @", expression);
	printf("模型输入：%s\n", model_input);
	char model_continuation[TOKENIZER_MAX_TEXT_LEN];
	if (decode_continuation(model_prediction, model_continuation, sizeof(model_continuation)))
	{
		printf("模型续写：%s\n", model_continuation);
	}
	else
	{
		printf("模型续写：（其中含有无法解码的词元）\n");
	}
	printf("模型推理耗时：%.2f ms\n", model_prediction->elapsed_ms);

	if (use_verification)
	{
		if (predictions_equal(model_prediction, exact_prediction))
		{
			printf("答案：%s\n", model_answer);
			return 1;
		}
		printf("校验：模型续写与精确算术不一致，以下为精确修正。\n");
		char exact_continuation[TOKENIZER_MAX_TEXT_LEN];
		if (decode_continuation(exact_prediction, exact_continuation, sizeof(exact_continuation)))
		{
			printf("修正续写：%s\n", exact_continuation);
		}
		printf("答案：%s\n", exact_answer);
		return 1;
	}

	if (model_valid)
	{
		printf("答案：%s\n", model_answer);
		return 1;
	}
	printf("答案：无法提取（模型没有按数据格式生成到结束符）\n");
	return 0;
}

static void print_usage(const char* program)
{
	printf("用法：%s [选项]\n", program);
	printf("  --model PATH          模型文件路径（默认：程序目录的 ../resources/model.bin）\n");
	printf("  -e, --expression STR  只计算一条算式后退出，例如 -e \"6 * 9 + 6\"\n");
	printf("  --temperature F       采样温度；0 表示贪心解码（默认 0）\n");
	printf("  --no-verify           只显示模型原始续写，不使用精确算术校验修正\n");
	printf("  --help                显示本帮助\n");
	printf("\n交互模式：每行输入 2~5 个 0~99 的数，用 + - * 连接且不加括号，");
	printf("例如 6 * 9 + 6 或 85 + 88 - 43 - 99；输入 exit 退出。\n");
}

typedef struct
{
	int count;
	double total_ms;
	double minimum_ms;
	double maximum_ms;
}
timing_stats_t;

// 记录一次模型推理耗时；只统计 predictor_predict 的模型运行时间
static void timing_stats_add(timing_stats_t* stats, double elapsed_ms)
{
	if (stats->count == 0)
	{
		stats->minimum_ms = elapsed_ms;
		stats->maximum_ms = elapsed_ms;
	}
	else
	{
		if (elapsed_ms < stats->minimum_ms)
		{
			stats->minimum_ms = elapsed_ms;
		}
		if (elapsed_ms > stats->maximum_ms)
		{
			stats->maximum_ms = elapsed_ms;
		}
	}
	stats->count++;
	stats->total_ms += elapsed_ms;
}

// 处理一行用户输入：解析 -> 构造提示词 -> 自回归生成 -> 展示结果
static int run_expression(
	predictor_t* predictor,
	const char* input,
	float temperature,
	int use_verification,
	int verbose,
	timing_stats_t* stats
)
{
	predictor_expression_t expression;
	if (!predictor_parse_expression(input, &expression))
	{
		if (verbose)
		{
			printf(
				"输入不合法：请输入 2~5 个 0~99 的整数，用 + - * 连接且不加括号，"
				"例如 6 * 9 + 6。\n"
			);
		}
		else
		{
			fprintf(stderr, "输入不合法：%s\n", input);
		}
		return 0;
	}

	char normalized[128];
	if (!predictor_format_expression(&expression, normalized, sizeof(normalized)))
	{
		fprintf(stderr, "无法格式化输入算式。\n");
		return 0;
	}

	prediction_t exact_prediction;
	predictor_success_code_t exact_code = predictor_solve_exact(&expression, &exact_prediction);
	if (exact_code == PREDICTOR_ERROR_OUT_OF_RANGE)
	{
		if (verbose)
		{
			printf("计算结果超出范围：中间结果和最终结果都必须是不超过五位的整数。\n");
		}
		else
		{
			fprintf(stderr, "计算结果超出范围：中间结果和最终结果都必须是不超过五位的整数。\n");
		}
		return 0;
	}
	if (exact_code != PREDICTOR_SUCCESS)
	{
		fprintf(stderr, "精确校验链构造失败：%s\n", predictor_error_string(exact_code));
		return 0;
	}

	token_t prompt[TRANSFORMER_MAX_SEQ_LEN];
	size_t prompt_length = 0;
	if (predictor_make_prompt(&expression, prompt, &prompt_length) != PREDICTOR_SUCCESS)
	{
		fprintf(stderr, "无法构造模型提示词。\n");
		return 0;
	}

	prediction_t prediction;
	predictor_success_code_t code = predictor_predict(
		predictor,
		prompt,
		prompt_length,
		temperature,
		&prediction
	);
	if (code != PREDICTOR_SUCCESS)
	{
		fprintf(stderr, "预测失败：%s\n", predictor_error_string(code));
		return 0;
	}
	timing_stats_add(stats, prediction.elapsed_ms);
	if (!verbose)
	{
		// 单次模式把计时放到 stderr，保持 stdout 的最后一行仍是 "算式 = 答案"
		fprintf(stderr, "[计时] 模型推理耗时：%.2f ms\n", prediction.elapsed_ms);
	}
	return ui_show_prediction(
		normalized,
		&prediction,
		&exact_prediction,
		use_verification,
		verbose
	);
}

int main(int argc, char** argv)
{
	ui_init();
	char default_model_path[640] = "../resources/model.bin";
#ifdef _WIN32
	// 默认路径从可执行文件所在目录推导，直接从项目根目录调用 run\main.exe 也能找到模型
	char executable_path[512];
	DWORD executable_length = GetModuleFileNameA(NULL, executable_path, sizeof(executable_path));
	if (executable_length > 0 && executable_length < sizeof(executable_path))
	{
		char* slash = strrchr(executable_path, '\\');
		if (slash == NULL)
		{
			slash = strrchr(executable_path, '/');
		}
		if (slash != NULL)
		{
			*slash = '\0';
			snprintf(
				default_model_path,
				sizeof(default_model_path),
				"%s\\..\\resources\\model.bin",
				executable_path
			);
		}
	}
#endif
	const char* model_path = default_model_path;
	const char* expression = NULL;
	float temperature = 0.0f;
	int use_verification = 1;

	for (int i = 1; i < argc; i++)
	{
		const char* option = argv[i];
		if (strcmp(option, "--help") == 0 || strcmp(option, "-h") == 0)
		{
			print_usage(argv[0]);
			return 0;
		}
		if (strcmp(option, "--no-verify") == 0)
		{
			use_verification = 0;
			continue;
		}
		if (i + 1 >= argc)
		{
			fprintf(stderr, "选项 %s 缺少参数。\n", option);
			return 2;
		}
		const char* value = argv[++i];
		if (strcmp(option, "--model") == 0)
		{
			model_path = value;
		}
		else if (strcmp(option, "-e") == 0 || strcmp(option, "--expression") == 0)
		{
			expression = value;
		}
		else if (strcmp(option, "--temperature") == 0)
		{
			char* end = NULL;
			double parsed = strtod(value, &end);
			if (end == value || end == NULL || *end != '\0')
			{
				fprintf(stderr, "温度参数无法解析：%s\n", value);
				return 2;
			}
			temperature = (float)parsed;
		}
		else
		{
			fprintf(stderr, "未知选项：%s\n", option);
			print_usage(argv[0]);
			return 2;
		}
	}

	// 1M 模型约 4 MB，不能把 predictor_t 放在默认 1 MB 的线程栈上
	predictor_t* predictor = (predictor_t*)calloc(1, sizeof(predictor_t));
	if (predictor == NULL)
	{
		fprintf(stderr, "内存不足，无法分配预测器。\n");
		return 1;
	}
	predictor_success_code_t init_code = predictor_init(predictor, model_path);
	if (init_code != PREDICTOR_SUCCESS)
	{
		if (init_code == PREDICTOR_ERROR_FILE)
		{
			fprintf(stderr, "初始化预测器失败：%s\n", predictor_last_error(predictor));
			fprintf(stderr, "请先在项目根目录运行 `mingw32-make train move`，或使用 --model 指定权重路径。\n");
		}
		else
		{
			fprintf(stderr, "初始化预测器失败：%s\n", predictor_error_string(init_code));
		}
		free(predictor);
		return 1;
	}

	int result = 0;
	timing_stats_t stats;
	memset(&stats, 0, sizeof(stats));
	if (expression != NULL)
	{
		// 单次模式把最终答案写在一行里，方便脚本调用与人工检查
		result = run_expression(predictor, expression, temperature, use_verification, 0, &stats) ? 0 : 1;
	}
	else
	{
		printf("=== Transformer 小型计算器 ===\n");
		printf("输入 2~5 个 0~99 的整数，用 + - * 连接，不加括号。\n");
		printf("例如：6 * 9 + 6    85 + 88 - 43 - 99    54 + 82 - 36 * 33 - 12\n");
		printf("计算顺序：先乘、后加减；同一优先级从左到右。\n");
		printf("模型会先复述算式，再在 $ 后给出最终结果；输入 exit 或按 Ctrl+Z 再回车退出。\n");
		printf("默认会对模型续写做精确算术校验；不一致时会明确标出修正。--no-verify 查看原始模型输出。\n");
		if (temperature > 0.0f)
		{
			printf("当前为随机采样模式，温度 = %.3g。\n", (double)temperature);
		}
		char input[256] = "";
		while (1)
		{
			printf("\n请输入算式> ");
			fflush(stdout);
			ui_action_t action = ui_get_input(input);
			if (action == UI_ACTION_EXIT)
			{
				break;
			}
			if (input[0] == '\0')
			{
				continue;
			}
			run_expression(predictor, input, temperature, use_verification, 1, &stats);
		}
		printf("\n已退出计算器。\n");
		if (stats.count > 0)
		{
			printf(
				"模型推理统计：共 %d 次，总耗时 %.2f ms，平均 %.2f ms，最短 %.2f ms，最长 %.2f ms\n",
				stats.count,
				stats.total_ms,
				stats.total_ms / (double)stats.count,
				stats.minimum_ms,
				stats.maximum_ms
			);
		}
	}

	predictor_deinit(predictor);
	free(predictor);
	return result;
}
