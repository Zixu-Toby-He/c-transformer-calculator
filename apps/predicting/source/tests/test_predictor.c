#include <stdio.h>
#include <string.h>
#include "predictor.h"

static int failures = 0;

static void expect(int condition, const char* message)
{
	if (!condition)
	{
		fprintf(stderr, "失败：%s\n", message);
		failures++;
	}
}

static int parses(const char* text, int count, const int* values, const char* operators)
{
	predictor_expression_t expression;
	if (!predictor_parse_expression(text, &expression))
	{
		return 0;
	}
	if (expression.operand_count != count || memcmp(expression.values, values, (size_t)count * sizeof(int)) != 0)
	{
		return 0;
	}
	return memcmp(expression.operators, operators, (size_t)(count - 1)) == 0;
}

int main(void)
{
	const int two_values[] = {12, 3};
	const int three_values[] = {6, 9, 6};
	const int five_values[] = {54, 82, 36, 33, 12};

	expect(parses("12 + 3", 2, two_values, "+"), "应接受普通两数加法");
	expect(parses("  99 * 99 =  ", 2, (const int[]){99, 99}, "*"), "应忽略空白和可选等号");
	expect(parses("6 * 9 + 6", 3, three_values, "*+"), "应接受三数混合运算");
	expect(parses("7 * 08", 2, (const int[]){7, 8}, "*"), "应接受两位带前导零的写法");
	expect(parses("54 + 82 - 36 * 33 - 12", 5, five_values, "+-*-"), "应接受五个数、四个运算符");
	expect(parses("0-0", 2, (const int[]){0, 0}, "-"), "应接受无空格的减法");

	expect(!parses("1 + 2 + 3 + 4 + 5 + 6", 0, NULL, ""), "六个数超出上限，必须拒绝");
	expect(!parses("100 + 2", 0, NULL, ""), "三位输入数字必须拒绝");
	expect(!parses("12 / 3", 0, NULL, ""), "不支持的运算符必须拒绝");
	expect(!parses("-1 + 2", 0, NULL, ""), "负数输入不在范围内");
	expect(!parses("(1 + 2) * 3", 0, NULL, ""), "不支持括号");
	expect(!parses("12 + 3 = 15", 0, NULL, ""), "只接受算式，不解析带答案的整行");
	expect(!parses("12 3", 0, NULL, ""), "缺少运算符必须拒绝");
	expect(!parses("12 +", 0, NULL, ""), "缺少操作数必须拒绝");
	expect(!parses("", 0, NULL, ""), "空输入必须拒绝");

	predictor_expression_t expression;
	expect(predictor_parse_expression("6 * 9 + 6", &expression), "解析多步算式应成功");
	char normalized[128];
	expect(predictor_format_expression(&expression, normalized, sizeof(normalized)), "格式化多步算式应成功");
	expect(strcmp(normalized, "6 * 9 + 6") == 0, "规范字符串应为 6 * 9 + 6");

	// 提示词使用原始编码，最后停在 @，让模型自己续写完整推理链和答案
	token_t prompt[TRANSFORMER_MAX_SEQ_LEN];
	size_t prompt_length = 0;
	expect(predictor_make_prompt(&expression, prompt, &prompt_length) == PREDICTOR_SUCCESS,
		"构造多步提示词应当成功");
	expect(prompt_length == 8 && prompt[0] == TOKEN_START && prompt[7] == TOKEN_THINK_OPEN,
		"提示词 # 6 * 9 + 6 = @ 应编码成 8 个 token，并以 @ 结尾");
	expect(prompt[1] == 6 && prompt[2] == TOKEN_STAR && prompt[3] == 9 && prompt[4] == TOKEN_PLUS
		&& prompt[5] == 6 && prompt[6] == TOKEN_EQUAL,
		"多步提示词中的数字和运算符顺序应正确");

	expect(predictor_parse_expression("54 + 82 - 36 * 33 - 12", &expression), "应解析五数算式");
	expect(predictor_make_prompt(&expression, prompt, &prompt_length) == PREDICTOR_SUCCESS,
		"构造五数提示词应当成功");
	expect(prompt_length == 17 && prompt[prompt_length - 1] == TOKEN_THINK_OPEN,
		"五数算式（含两位数）应编码成 17 个 token 并以 @ 结尾");

	predictor_expression_t invalid;
	memset(&invalid, 0, sizeof(invalid));
	invalid.operand_count = 6;
	expect(predictor_make_prompt(&invalid, prompt, &prompt_length) == PREDICTOR_ERROR_ARGUMENT,
		"构造提示词时应拒绝六个操作数");
	invalid.operand_count = 2;
	invalid.values[0] = 100;
	invalid.values[1] = 1;
	invalid.operators[0] = '+';
	expect(predictor_make_prompt(&invalid, prompt, &prompt_length) == PREDICTOR_ERROR_ARGUMENT,
		"构造提示词时应拒绝三位操作数");
	invalid.values[0] = 1;
	invalid.values[1] = 2;
	invalid.operators[0] = '/';
	expect(predictor_make_prompt(&invalid, prompt, &prompt_length) == PREDICTOR_ERROR_ARGUMENT,
		"构造提示词时应拒绝不支持的运算符");

	// 精确校验链：检查乘法优先、同级从左到右、负中间值和范围限制
	prediction_t exact;
	char exact_text[512];
	expect(predictor_parse_expression("6 * 9 + 6", &expression), "解析 6 * 9 + 6 应成功");
	expect(predictor_solve_exact(&expression, &exact) == PREDICTOR_SUCCESS, "精确求解 6 * 9 + 6 应成功");
	expect(tokenizer_decode_tokens(exact.tokens, exact.length, exact_text, sizeof(exact_text)) == TOKENIZER_SUCCESS,
		"精确链解码应成功");
	expect(strcmp(exact_text, "6 * 9 + 6 = 54 + 6 = 60 $ 60") == 0,
		"6 * 9 + 6 的精确续写应为 6 * 9 + 6 = 54 + 6 = 60 $ 60");
	expect(exact.reached_end == 1 && exact.tokens[exact.length - 1] == TOKEN_END,
		"精确链必须包含结束符");

	expect(predictor_parse_expression("1 + 2 * 3", &expression), "解析 1 + 2 * 3 应成功");
	expect(predictor_solve_exact(&expression, &exact) == PREDICTOR_SUCCESS, "精确求解 1 + 2 * 3 应成功");
	tokenizer_decode_tokens(exact.tokens, exact.length, exact_text, sizeof(exact_text));
	expect(strcmp(exact_text, "1 + 2 * 3 = 1 + 6 = 7 $ 7") == 0,
		"乘法必须优先于加法：1 + 2 * 3 应先算 2 * 3");

	expect(predictor_parse_expression("54 + 82 - 36 * 33 - 12", &expression), "解析五数算式应成功");
	expect(predictor_solve_exact(&expression, &exact) == PREDICTOR_SUCCESS, "精确求解五数算式应成功");
	tokenizer_decode_tokens(exact.tokens, exact.length, exact_text, sizeof(exact_text));
	expect(strcmp(
		exact_text,
		"54 + 82 - 36 * 33 - 12 = 54 + 82 - 1188 - 12 = 136 - 1188 - 12 = -1052 - 12 = -1064 $ -1064"
	) == 0, "五数算式的逐级化简链应正确并包含负中间值");

	expect(predictor_parse_expression("99 * 99 * 99", &expression), "解析 99 * 99 * 99 应成功");
	expect(predictor_solve_exact(&expression, &exact) == PREDICTOR_ERROR_OUT_OF_RANGE,
		"99 * 99 * 99 超出五位整数范围，应报 OUT_OF_RANGE");

	if (failures == 0)
	{
		printf("predictor 自检通过：两数及 2~5 数解析、优先级运算符、范围、边界和提示词构造均正确。\n");
	}
	return failures == 0 ? 0 : 1;
}
