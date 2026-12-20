#include <stddef.h>
#include <string.h>
#include "tokenizer.h"

// 所有 token，下标就是模型使用的编号
const char TOKENIZER_CHARS[TOKENIZER_VOCAB_SIZE] = {
	'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',	// 数字
	'+', '-', '*',										// 运算符
	'=',												// 等号
	'@',												// 代表 <think>
	'$',												// 代表 </think>
	'#',												// 代表 <start>
	'!',												// 代表 <end>
};

// 在数组中按字符查找词元编号
token_t tokenizer_token_from_char(char c)
{
	for (size_t i = 0; i < TOKENIZER_VOCAB_SIZE; i++)
	{
		if (TOKENIZER_CHARS[i] == c)
		{
			return (token_t)i;
		}
	}
	return TOKENIZER_INVALID_TOKEN;
}

// 根据编号取回字符，编号非法时返回 '\0'
char tokenizer_token_to_char(token_t token)
{
	if (token >= TOKENIZER_VOCAB_SIZE)
	{
		return '\0';
	}
	return TOKENIZER_CHARS[token];
}

// 编号 0~9 恰好对应十个数字
int tokenizer_is_digit(token_t token)
{
	return token < 10;
}

// 只转换真实字符，空格和换行会被略过
tokenizer_success_code_t tokenizer_encode_text(
	const char* text,
	token_t* tokens,
	size_t capacity,
	size_t* out_len
)
{
	if (text == NULL || tokens == NULL)
	{
		return TOKENIZER_ERROR_NULL;
	}

	size_t count = 0;
	for (size_t i = 0; text[i] != '\0'; i++)
	{
		char c = text[i];
		// 数据文件中的排版空白不占 token
		if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
		{
			continue;
		}
		token_t token = tokenizer_token_from_char(c);
		if (token == TOKENIZER_INVALID_TOKEN)
		{
			return TOKENIZER_ERROR_INVALID_CHAR;
		}
		// 容量至少要为当前词元留一个位置
		if (count >= capacity)
		{
			return TOKENIZER_ERROR_BUFFER_TOO_SMALL;
		}
		tokens[count++] = token;
	}

	if (out_len != NULL)
	{
		*out_len = count;
	}
	return TOKENIZER_SUCCESS;
}

// 往输出缓冲区追加一个字符，统一检查容量
static tokenizer_success_code_t append_char(
	char* out,
	size_t capacity,
	size_t* length,
	char c
)
{
	// 需要额外留出最后的 '\0'
	if (*length + 1 >= capacity)
	{
		return TOKENIZER_ERROR_BUFFER_TOO_SMALL;
	}
	out[(*length)++] = c;
	return TOKENIZER_SUCCESS;
}

// 将 token 转回带空格的算式文本，规则与数据集保持一致
tokenizer_success_code_t tokenizer_decode_tokens(
	const token_t* tokens,
	size_t n_tokens,
	char* out,
	size_t capacity
)
{
	if (tokens == NULL || out == NULL)
	{
		return TOKENIZER_ERROR_NULL;
	}

	size_t length = 0;
	out[0] = '\0';
	token_t previous_token = TOKEN_START;
	for (size_t i = 0; i < n_tokens; i++)
	{
		token_t token = tokens[i];
		if (token == TOKEN_START)
		{
			continue;
		}
		if (token == TOKEN_END)
		{
			break;
		}
		if (token >= TOKENIZER_VOCAB_SIZE)
		{
			return TOKENIZER_ERROR_INVALID_CHAR;
		}

		char c = TOKENIZER_CHARS[token];
		if (tokenizer_is_digit(token))
		{
			// 相邻数字直接相接，因此 3、5 会解码成 "35"
			tokenizer_success_code_t code = append_char(out, capacity, &length, c);
			if (code != TOKENIZER_SUCCESS)
			{
				return code;
			}
			previous_token = token;
		}
		else
		{
			// 符号与前文之间放一个空格；若前文已经以空格结尾则不重复添加
			if (length > 0 && out[length - 1] != ' ')
			{
				tokenizer_success_code_t code = append_char(out, capacity, &length, ' ');
				if (code != TOKENIZER_SUCCESS)
				{
					return code;
				}
			}
			tokenizer_success_code_t code = append_char(out, capacity, &length, c);
			if (code != TOKENIZER_SUCCESS)
			{
				return code;
			}
			/*
			 * 答案为负数时数据写作 "= -3"：这里的减号是一元负号，
			 * 不能像二元减号那样再在它和数字之间插入空格。
			 */
			int unary_minus = token == TOKEN_MINUS
				&& (previous_token == TOKEN_EQUAL || previous_token == TOKEN_THINK_OPEN
					|| previous_token == TOKEN_THINK_CLOSE || previous_token == TOKEN_START)
				&& i + 1 < n_tokens && tokenizer_is_digit(tokens[i + 1]);
			if (!unary_minus)
			{
				// 符号后面先放一个空格，最后统一去掉多余尾部空格
				code = append_char(out, capacity, &length, ' ');
				if (code != TOKENIZER_SUCCESS)
				{
					return code;
				}
			}
			previous_token = token;
		}
	}

	// 去掉符号后遗留的尾部空格
	while (length > 0 && out[length - 1] == ' ')
	{
		length--;
	}
	out[length] = '\0';
	return TOKENIZER_SUCCESS;
}

// 兼容接口：自动在首尾补上 # 与 !
tokenizer_success_code_t translate_from_str_to_tokens(token_t* tokens, const char* str)
{
	if (tokens == NULL || str == NULL)
	{
		return TOKENIZER_ERROR_NULL;
	}

	token_t raw[TOKENIZER_MAX_TOKENS];
	size_t raw_count = 0;
	tokenizer_success_code_t code = tokenizer_encode_text(str, raw, TOKENIZER_MAX_TOKENS, &raw_count);
	if (code != TOKENIZER_SUCCESS)
	{
		return code;
	}

	size_t count = 0;
	// 字符串中已经显式写了 # 时不再重复添加
	if (raw_count == 0 || raw[0] != TOKEN_START)
	{
		tokens[count++] = TOKEN_START;
	}
	for (size_t i = 0; i < raw_count; i++)
	{
		if (count >= TOKENIZER_MAX_TOKENS)
		{
			return TOKENIZER_ERROR_BUFFER_TOO_SMALL;
		}
		tokens[count++] = raw[i];
	}
	// 同理，不重复添加末尾的 !
	if (raw_count == 0 || raw[raw_count - 1] != TOKEN_END)
	{
		if (count >= TOKENIZER_MAX_TOKENS)
		{
			return TOKENIZER_ERROR_BUFFER_TOO_SMALL;
		}
		tokens[count++] = TOKEN_END;
	}
	return TOKENIZER_SUCCESS;
}

// 兼容接口：读到结束符 ! 后解码，要求调用者提供足够大的 str
tokenizer_success_code_t translate_from_tokens_to_str(char* str, const token_t* tokens)
{
	if (str == NULL || tokens == NULL)
	{
		return TOKENIZER_ERROR_NULL;
	}

	size_t count = 0;
	while (count < TOKENIZER_MAX_TOKENS && tokens[count] != TOKEN_END)
	{
		count++;
	}
	if (count >= TOKENIZER_MAX_TOKENS)
	{
		return TOKENIZER_ERROR_MISSING_END;
	}

	char temp[TOKENIZER_MAX_TEXT_LEN];
	tokenizer_success_code_t code = tokenizer_decode_tokens(tokens, count + 1, temp, sizeof(temp));
	if (code != TOKENIZER_SUCCESS)
	{
		return code;
	}
	memcpy(str, temp, strlen(temp) + 1);
	return TOKENIZER_SUCCESS;
}
