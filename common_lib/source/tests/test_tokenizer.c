#include <stdio.h>
#include <string.h>
#include "tokenizer.h"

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
	char* alphabet = "0123456789+-*=@$#!";
	expect(memcmp(TOKENIZER_CHARS, alphabet, TOKENIZER_VOCAB_SIZE) == 0, "词表字符与编号不一致");

	// 原始编码不自动加首尾标记，适合拼出 "# 12 + 3 = @" 这样的提示词
	const char* prompt = "# 12 + 3 = @";
	token_t prompt_tokens[TOKENIZER_MAX_TOKENS];
	size_t prompt_length = 0;
	expect(tokenizer_encode_text(prompt, prompt_tokens, TOKENIZER_MAX_TOKENS, &prompt_length) == TOKENIZER_SUCCESS,
		"提示词编码应当成功");
	expect(prompt_length == 7, "提示词 # 12 + 3 = @ 应有 7 个 token");
	expect(prompt_tokens[0] == TOKEN_START && prompt_tokens[6] == TOKEN_THINK_OPEN,
		"提示词的首尾标记应为 # 和 @");

	char decoded[TOKENIZER_MAX_TEXT_LEN];
	expect(tokenizer_decode_tokens(prompt_tokens, prompt_length, decoded, sizeof(decoded)) == TOKENIZER_SUCCESS,
		"提示词解码应当成功");
	expect(strcmp(decoded, "12 + 3 = @") == 0, "提示词解码后的空格和数字应正确");

	// 兼容接口会自动加上 #、!；解码会去掉这两个标记及多余空格
	const char* equation = "12 + 3 = @ 12 + 3 = 15 $ 15";
	token_t tokens[TOKENIZER_MAX_TOKENS];
	expect(translate_from_str_to_tokens(tokens, equation) == TOKENIZER_SUCCESS, "完整算式编码应当成功");
	expect(tokens[0] == TOKEN_START && tokens[1] == 1 && tokens[2] == 2 && tokens[3] == TOKEN_PLUS,
		"完整算式开头应为 #、1、2、+");
	expect(tokens[17] == TOKEN_END, "完整算式应以 ! 结束");

	char restored[TOKENIZER_MAX_TEXT_LEN];
	expect(translate_from_tokens_to_str(restored, tokens) == TOKENIZER_SUCCESS, "完整算式解码应当成功");
	expect(strcmp(restored, equation) == 0, "解码结果应与原算式一致，两位数不能拆开");

	// 负号和数字之间的关系也要保持
	const char* negative = "5 - 8 = @ 5 - 8 = -3 $ -3";
	translate_from_str_to_tokens(tokens, negative);
	translate_from_tokens_to_str(restored, tokens);
	expect(strcmp(restored, negative) == 0, "负数答案解码应正确");

	// 显式写了 #、! 时不应再重复添加
	translate_from_str_to_tokens(tokens, "# 1 + 1 = 2 !");
	expect(tokens[0] == TOKEN_START && tokens[1] != TOKEN_START, "已有 # 时不应重复添加");
	translate_from_tokens_to_str(restored, tokens);
	expect(strcmp(restored, "1 + 1 = 2") == 0, "显式标记不应出现在解码文本里");

	// 错误输入和缓冲区边界
	expect(tokenizer_encode_text("1 / 2", prompt_tokens, TOKENIZER_MAX_TOKENS, &prompt_length)
		== TOKENIZER_ERROR_INVALID_CHAR, "不支持的 / 应报非法字符");
	expect(tokenizer_encode_text("123", prompt_tokens, 2, &prompt_length)
		== TOKENIZER_ERROR_BUFFER_TOO_SMALL, "容量不足应报缓冲区错误");
	expect(tokenizer_decode_tokens(prompt_tokens, prompt_length, decoded, 1)
		== TOKENIZER_ERROR_BUFFER_TOO_SMALL, "解码缓冲区不足应报错");
	expect(tokenizer_token_from_char('/') == TOKENIZER_INVALID_TOKEN, "未知字符应返回非法 token");

	if (failures == 0)
	{
		printf("tokenizer 自检通过：原始编码、解码、自动 #/!、负数、边界错误均正确。\n");
	}
	return failures == 0 ? 0 : 1;
}
