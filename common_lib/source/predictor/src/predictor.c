#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#include "predictor.h"

// SplitMix64：用于温度大于 0 时的随机采样，不影响贪心解码
static uint64_t next_random(uint64_t* state)
{
	uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

// 高精度墙钟计时：Windows 用 QueryPerformanceCounter，其他平台退回 clock()
static double monotonic_seconds(void)
{
#ifdef _WIN32
	LARGE_INTEGER frequency;
	LARGE_INTEGER counter;
	QueryPerformanceFrequency(&frequency);
	QueryPerformanceCounter(&counter);
	return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
	return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

// 把模型输出的 logits 变成概率分布；temperature 只影响随机采样，不改变模型
static void logits_to_probabilities(const float* logits, float temperature, float* probabilities)
{
	float maximum = logits[0];
	for (size_t v = 1; v < TRANSFORMER_VOCAB_SIZE; v++)
	{
		if (logits[v] > maximum)
		{
			maximum = logits[v];
		}
	}

	float denominator = 0.0f;
	for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
	{
		probabilities[v] = expf((logits[v] - maximum) / temperature);
		denominator += probabilities[v];
	}
	for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
	{
		probabilities[v] /= denominator;
	}
}

// 加载模型并分配一份前向缓存
predictor_success_code_t predictor_init(predictor_t* predictor, const char* model_path)
{
	if (predictor == NULL || model_path == NULL)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	memset(predictor, 0, sizeof(*predictor));
	char load_error[256] = "";
	int activation = TRANSFORMER_ACTIVATION_RELU;
	float softplus_beta = 0.0f;
	if (transformer_model_load(
			&predictor->model,
			model_path,
			&activation,
			&softplus_beta,
			load_error,
			sizeof(load_error)
		) != 0)
	{
		snprintf(predictor->error, sizeof(predictor->error), "%s", load_error);
		return PREDICTOR_ERROR_FILE;
	}
	predictor->softplus_beta = activation == TRANSFORMER_ACTIVATION_SOFTPLUS ? softplus_beta : 0.0f;
	predictor->cache = (transformer_cache_t*)calloc(1, sizeof(transformer_cache_t));
	if (predictor->cache == NULL)
	{
		snprintf(predictor->error, sizeof(predictor->error), "内存不足，无法分配推理缓存");
		return PREDICTOR_ERROR_MEMORY;
	}
	predictor->rng_state = 0x243F6A8885A308D3ULL;
	predictor->ready = 1;
	return PREDICTOR_SUCCESS;
}

void predictor_deinit(predictor_t* predictor)
{
	if (predictor != NULL)
	{
		free(predictor->cache);
		predictor->cache = NULL;
		predictor->ready = 0;
	}
}

const char* predictor_last_error(const predictor_t* predictor)
{
	if (predictor == NULL || predictor->error[0] == '\0')
	{
		return "未知预测错误";
	}
	return predictor->error;
}

const char* predictor_error_string(predictor_success_code_t code)
{
	switch (code)
	{
	case PREDICTOR_SUCCESS:
		return "成功";
	case PREDICTOR_ERROR_FILE:
		return "模型文件无法读取或格式不匹配";
	case PREDICTOR_ERROR_ARGUMENT:
		return "传给预测器的参数不合法";
	case PREDICTOR_ERROR_MEMORY:
		return "预测器内存分配失败";
	case PREDICTOR_ERROR_OUT_OF_RANGE:
		return "算式的中间结果或最终结果超出五位整数范围";
	default:
		return "未知预测错误";
	}
}

// 自回归生成：每次把新词元接到提示词后面，再让模型预测下一个
predictor_success_code_t predictor_predict(
	predictor_t* predictor,
	const token_t* tokens,
	size_t n_tokens,
	float temperature,
	prediction_t* prediction
)
{
	if (predictor == NULL || !predictor->ready || predictor->cache == NULL
		|| tokens == NULL || prediction == NULL || n_tokens == 0
		|| n_tokens >= TRANSFORMER_MAX_SEQ_LEN)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	if (!(temperature > 0.0f) && temperature != 0.0f)
	{
		// NaN 等异常温度值不允许悄悄变成贪心模式
		return PREDICTOR_ERROR_ARGUMENT;
	}

	memset(prediction, 0, sizeof(*prediction));
	double inference_started = monotonic_seconds();
	token_t sequence[TRANSFORMER_MAX_SEQ_LEN];
	memcpy(sequence, tokens, n_tokens * sizeof(token_t));
	size_t length = n_tokens;

	while (length < TRANSFORMER_MAX_SEQ_LEN)
	{
		transformer_forward(
			&predictor->model,
			sequence,
			length,
			predictor->cache,
			predictor->softplus_beta
		);
		const float* logits = predictor->cache->logits[length - 1];
		float probabilities[TRANSFORMER_VOCAB_SIZE];
		token_t chosen = 0;

		if (temperature > 0.0f)
		{
			logits_to_probabilities(logits, temperature, probabilities);
			uint64_t random_value = next_random(&predictor->rng_state);
			double unit = (double)(random_value >> 11) * (1.0 / 9007199254740992.0);
			double cumulative = 0.0;
			// 浮点累加的尾差可能让 unit 略大于总和，默认选 0 而不是结束符
			chosen = 0;
			for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
			{
				cumulative += probabilities[v];
				if (unit < cumulative)
				{
					chosen = (token_t)v;
					break;
				}
			}
		}
		else
		{
			// 贪心解码：选 logits 最大的编号；同时计算概率用于展示置信度
			float maximum = logits[0];
			for (size_t v = 1; v < TRANSFORMER_VOCAB_SIZE; v++)
			{
				if (logits[v] > maximum)
				{
					maximum = logits[v];
					chosen = (token_t)v;
				}
			}
			logits_to_probabilities(logits, 1.0f, probabilities);
		}

		prediction->tokens[prediction->length] = chosen;
		prediction->probabilities[prediction->length] = probabilities[chosen];
		prediction->length++;
		sequence[length++] = chosen;
		if (chosen == TOKEN_END)
		{
			prediction->reached_end = 1;
			break;
		}
	}

	prediction->elapsed_ms = (monotonic_seconds() - inference_started) * 1000.0;
	return PREDICTOR_SUCCESS;
}

// 跳过输入中的普通空白字符
static const char* skip_spaces(const char* text)
{
	while (*text != '\0' && isspace((unsigned char)*text))
	{
		text++;
	}
	return text;
}

// 解析一串 1~2 位十进制数字；三位数视为超出题目的输入范围
static int parse_operand(const char** cursor, int* value)
{
	const char* text = *cursor;
	if (!isdigit((unsigned char)*text))
	{
		return 0;
	}
	int number = 0;
	int digits = 0;
	while (isdigit((unsigned char)*text))
	{
		if (digits >= 2)
		{
			return 0;
		}
		number = number * 10 + (*text - '0');
		digits++;
		text++;
	}
	*cursor = text;
	*value = number;
	return number >= 0 && number <= 99;
}

int predictor_parse_expression(
	const char* expression,
	predictor_expression_t* result
)
{
	if (expression == NULL || result == NULL)
	{
		return 0;
	}
	predictor_expression_t parsed;
	memset(&parsed, 0, sizeof(parsed));
	const char* cursor = skip_spaces(expression);
	int operand_count = 1;
	if (!parse_operand(&cursor, &parsed.values[0]))
	{
		return 0;
	}

	while (1)
	{
		cursor = skip_spaces(cursor);
		if (*cursor == '\0' || *cursor == '=')
		{
			break;
		}
		char op = *cursor;
		if (op != '+' && op != '-' && op != '*')
		{
			return 0;
		}
		// 已经有 5 个数时不能再接第 6 个数
		if (operand_count >= PREDICTOR_MAX_OPERANDS)
		{
			return 0;
		}
		cursor++;
		cursor = skip_spaces(cursor);
		if (!parse_operand(&cursor, &parsed.values[operand_count]))
		{
			return 0;
		}
		parsed.operators[operand_count - 1] = op;
		operand_count++;
	}
	if (operand_count < 2)
	{
		return 0;
	}
	// 允许用户模仿 calculator 输入一个尾随等号，例如 "12 + 3 ="
	if (*cursor == '=')
	{
		cursor++;
		cursor = skip_spaces(cursor);
	}
	if (*cursor != '\0')
	{
		return 0;
	}
	parsed.operand_count = operand_count;
	*result = parsed;
	return 1;
}

// 按规范空格格式输出一组数值与运算符
static int format_values(
	const int* values,
	const char* operators,
	int operand_count,
	char* out,
	size_t capacity
)
{
	if (values == NULL || operators == NULL || out == NULL || operand_count < 1
		|| operand_count > PREDICTOR_MAX_OPERANDS)
	{
		return 0;
	}
	int written = snprintf(out, capacity, "%d", values[0]);
	if (written < 0 || (size_t)written >= capacity)
	{
		return 0;
	}
	size_t used = (size_t)written;
	for (int i = 0; i < operand_count - 1; i++)
	{
		written = snprintf(
			out + used,
			capacity - used,
			" %c %d",
			operators[i],
			values[i + 1]
		);
		if (written < 0 || used + (size_t)written >= capacity)
		{
			return 0;
		}
		used += (size_t)written;
	}
	return 1;
}

int predictor_format_expression(
	const predictor_expression_t* expression,
	char* out,
	size_t capacity
)
{
	if (expression == NULL || expression->operand_count < 2
		|| expression->operand_count > PREDICTOR_MAX_OPERANDS)
	{
		return 0;
	}
	return format_values(
		expression->values,
		expression->operators,
		expression->operand_count,
		out,
		capacity
	);
}

predictor_success_code_t predictor_make_prompt(
	const predictor_expression_t* expression,
	token_t* prompt,
	size_t* prompt_length
)
{
	if (
		(expression    == NULL)         ||
		(prompt        == NULL)         ||
		(prompt_length == NULL)         ||
		(expression->operand_count < 2) ||
		(expression->operand_count > PREDICTOR_MAX_OPERANDS)
	)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	for (int i = 0; i < expression->operand_count; i++)
	{
		if (expression->values[i] < 0 || expression->values[i] > 99)
		{
			return PREDICTOR_ERROR_ARGUMENT;
		}
	}
	for (int i = 0; i < expression->operand_count - 1; i++)
	{
		char op = expression->operators[i];
		if (op != '+' && op != '-' && op != '*')
		{
			return PREDICTOR_ERROR_ARGUMENT;
		}
	}

	char normalized[128];
	if (!predictor_format_expression(expression, normalized, sizeof(normalized)))
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	char text[160];
	int written = snprintf(text, sizeof(text), "# %s = @", normalized);
	if (written < 0 || (size_t)written >= sizeof(text))
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	tokenizer_success_code_t code = tokenizer_encode_text(
		text,
		prompt,
		TRANSFORMER_MAX_SEQ_LEN,
		prompt_length
	);
	if (code != TOKENIZER_SUCCESS)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	return PREDICTOR_SUCCESS;
}

predictor_success_code_t predictor_solve_exact(
	const predictor_expression_t* expression,
	prediction_t* prediction
)
{
	if (expression == NULL || prediction == NULL || expression->operand_count < 2
		|| expression->operand_count > PREDICTOR_MAX_OPERANDS)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	for (int i = 0; i < expression->operand_count; i++)
	{
		if (expression->values[i] < 0 || expression->values[i] > 99)
		{
			return PREDICTOR_ERROR_ARGUMENT;
		}
	}
	for (int i = 0; i < expression->operand_count - 1; i++)
	{
		char op = expression->operators[i];
		if (op != '+' && op != '-' && op != '*')
		{
			return PREDICTOR_ERROR_ARGUMENT;
		}
	}

	char original[128];
	if (!predictor_format_expression(expression, original, sizeof(original)))
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}

	// 构造与训练数据完全同格式的推理链：原式 = @ 原式 = 化简一步 = ... = 最终结果 $ 结果
	char line[768];
	int written = snprintf(line, sizeof(line), "%s = @ %s", original, original);
	if (written < 0 || (size_t)written >= sizeof(line))
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	size_t used = (size_t)written;

	int values[PREDICTOR_MAX_OPERANDS];
	char operators[PREDICTOR_MAX_OPERANDS - 1];
	memcpy(values, expression->values, sizeof(values));
	memcpy(operators, expression->operators, sizeof(operators));
	int operand_count = expression->operand_count;
	while (operand_count > 1)
	{
		// 先找最左边的乘法；没有乘法时从左到右计算 + 或 -
		int index = 0;
		while (index < operand_count - 1 && operators[index] != '*')
		{
			index++;
		}
		if (index == operand_count - 1)
		{
			index = 0;
		}

		long long left = values[index];
		long long right = values[index + 1];
		long long result = 0;
		if (operators[index] == '+')
		{
			result = left + right;
		}
		else if (operators[index] == '-')
		{
			result = left - right;
		}
		else
		{
			result = left * right;
		}
		if (result < -99999 || result > 99999)
		{
			return PREDICTOR_ERROR_OUT_OF_RANGE;
		}

		values[index] = (int)result;
		for (int i = index + 1; i < operand_count - 1; i++)
		{
			values[i] = values[i + 1];
		}
		for (int i = index; i < operand_count - 2; i++)
		{
			operators[i] = operators[i + 1];
		}
		operand_count--;

		char step[128];
		if (!format_values(values, operators, operand_count, step, sizeof(step)))
		{
			return PREDICTOR_ERROR_ARGUMENT;
		}
		written = snprintf(line + used, sizeof(line) - used, " = %s", step);
		if (written < 0 || used + (size_t)written >= sizeof(line))
		{
			return PREDICTOR_ERROR_ARGUMENT;
		}
		used += (size_t)written;
	}
	written = snprintf(line + used, sizeof(line) - used, " $ %d", values[0]);
	if (written < 0 || used + (size_t)written >= sizeof(line))
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}

	token_t encoded[TRANSFORMER_MAX_SEQ_LEN];
	size_t encoded_count = 0;
	if (tokenizer_encode_text(line, encoded, TRANSFORMER_MAX_SEQ_LEN, &encoded_count) != TOKENIZER_SUCCESS)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	size_t think_index = 0;
	while (think_index < encoded_count && encoded[think_index] != TOKEN_THINK_OPEN)
	{
		think_index++;
	}
	if (think_index + 1 >= encoded_count)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}
	size_t continuation_count = encoded_count - think_index - 1;
	if (continuation_count + 1 > TRANSFORMER_MAX_SEQ_LEN)
	{
		return PREDICTOR_ERROR_ARGUMENT;
	}

	memset(prediction, 0, sizeof(*prediction));
	for (size_t i = 0; i < continuation_count; i++)
	{
		prediction->tokens[i] = encoded[think_index + 1 + i];
		prediction->probabilities[i] = 1.0f;
	}
	prediction->tokens[continuation_count] = TOKEN_END;
	prediction->probabilities[continuation_count] = 1.0f;
	prediction->length = continuation_count + 1;
	prediction->reached_end = 1;
	return PREDICTOR_SUCCESS;
}
