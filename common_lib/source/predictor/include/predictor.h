#ifndef PREDICTOR_H
#define PREDICTOR_H

#include <stddef.h>
#include <stdint.h>
#include "tokenizer.h"
#include "transformer.h"

/*
 * 预测端只做自回归推理：把题面编成 "# 左操作数 运算符 右操作数 = @"，
 * 然后反复调用共享的 Transformer 前向传播，一次选出一个新 token，直到 !。
 * 模型权重由训练端写出，结构参数必须与 common/transformer 一致。
 */

typedef enum
{
	PREDICTOR_SUCCESS = 0,
	PREDICTOR_ERROR_FILE = 1,
	PREDICTOR_ERROR_ARGUMENT = 2,
	PREDICTOR_ERROR_MEMORY = 3,
	PREDICTOR_ERROR_OUT_OF_RANGE = 4,
}
predictor_success_code_t;

// 一次生成的续写（不包含输入的提示词），probabilities 是当时采样分布中选中项的概率
typedef struct
{
	size_t  length;
	int     reached_end;
	double  elapsed_ms;	// 本次 predictor_predict 自回归模型推理的实际耗时（毫秒）
	token_t tokens[TRANSFORMER_MAX_SEQ_LEN];
	float   probabilities[TRANSFORMER_MAX_SEQ_LEN];
}
prediction_t;

typedef struct
{
	transformer_model_t model;
	transformer_cache_t* cache;
	uint64_t rng_state;
	float softplus_beta;	// 0 表示 ReLU；大于 0 表示 Softplus(beta)
	int ready;
	char error[256];
}
predictor_t;

#define PREDICTOR_MAX_OPERANDS 5

// 用户输入解析后的算式：2~5 个 0~99 的数，以及 1~4 个 + - * 运算符
typedef struct
{
	int values[PREDICTOR_MAX_OPERANDS];
	char operators[PREDICTOR_MAX_OPERANDS - 1];
	int operand_count;
}
predictor_expression_t;

predictor_success_code_t predictor_init(predictor_t* predictor, const char* model_path);
void                     predictor_deinit(predictor_t* predictor);
const char*              predictor_last_error(const predictor_t* predictor);
const char*              predictor_error_string(predictor_success_code_t code);

/*
 * 从模型权重生成续写。
 * - tokens 是提示词对应的 token，n_tokens 为提示词长度。
 * - temperature <= 0 时贪心选择概率最大的词元；大于 0 时按 softmax(logits/T) 随机采样。
 * - prediction 只需要由调用者提供存储空间，函数会覆盖其中内容。
 */
predictor_success_code_t predictor_predict(
	predictor_t* predictor,
	const token_t* tokens,
	size_t n_tokens,
	float temperature,
	prediction_t* prediction
);

// 把用户输入解析为 2~5 个 0~99 的整数和 +、-、* 运算符；支持可选的行尾等号
int predictor_parse_expression(
	const char* expression,
	predictor_expression_t* result
);

// 把解析后的算式还原成规范字符串，例如 "6 * 9 + 6"
int predictor_format_expression(
	const predictor_expression_t* expression,
	char* out,
	size_t capacity
);

// 根据解析后的题目构造模型提示词 "# 6 * 9 + 6 = @" 并编码
predictor_success_code_t predictor_make_prompt(
	const predictor_expression_t* expression,
	token_t* prompt,
	size_t* prompt_length
);

/*
 * 使用确定性的逐级化简规则生成标准推理链，主要用于：
 * 1. 推理端的算术校验与修正，保证计算器功能可靠；
 * 2. 与原始模型续写逐 token 对比。
 * 它不会修改模型权重或训练过程；结果中的概率字段统一填 1。
 * 只要任一中间值或最终值超出 -99999~99999，就返回 OUT_OF_RANGE。
 */
predictor_success_code_t predictor_solve_exact(
	const predictor_expression_t* expression,
	prediction_t* prediction
);

#endif
