#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

/*
 * 字符级 tokenizer。
 *
 * 词表很小，每个字符就是一个 token：
 *   0~9：数字；10~13：+ - * =；14~17：@ $ # !
 * 其中 # 表示序列开始，! 表示序列结束，@ 和 $ 是数据中的推理起止标记。
 * 训练和推理共用同一套编号规则，避免两端对同一个字符给出不同编号。
 */

// 错误码
typedef enum
{
	TOKENIZER_SUCCESS = 0,
	TOKENIZER_ERROR_NULL = 1,
	TOKENIZER_ERROR_INVALID_CHAR = 2,
	TOKENIZER_ERROR_BUFFER_TOO_SMALL = 3,
	TOKENIZER_ERROR_MISSING_END = 4,
}
tokenizer_success_code_t;

// 词元
typedef uint8_t token_t;

// 词表大小以及固定缓冲区上限
enum
{
	TOKENIZER_VOCAB_SIZE = 18,
	TOKENIZER_MAX_TOKENS = 256,
	TOKENIZER_MAX_TEXT_LEN = 512,
	TOKENIZER_INVALID_TOKEN = 255,
};

// 常用特殊词元的编号，供模型和界面代码引用
typedef enum
{
	TOKEN_DIGIT_ZERO = 0,
	TOKEN_PLUS = 10,
	TOKEN_MINUS = 11,
	TOKEN_STAR = 12,
	TOKEN_EQUAL = 13,
	TOKEN_THINK_OPEN = 14,
	TOKEN_THINK_CLOSE = 15,
	TOKEN_START = 16,
	TOKEN_END = 17,
}
token_id_t;

// 按编号排列的 token 字符，便于查表
extern const char TOKENIZER_CHARS[TOKENIZER_VOCAB_SIZE];

// 字符与词元编号互转；非法字符返回 TOKENIZER_INVALID_TOKEN
token_t tokenizer_token_from_char(char c);
char tokenizer_token_to_char(token_t token);
int tokenizer_is_digit(token_t token);

/*
 * 原始编码：只转换实际字符、跳过空白，不自动添加 # 和 !。
 * 返回实际写入的 token 数。适合把提示词 "# 12 + 3 = @" 编成模型输入。
 */
tokenizer_success_code_t tokenizer_encode_text(
	const char* text,
	token_t* tokens,
	size_t capacity,
	size_t* out_len
);

/*
 * 解码 n_tokens 个词元，连续数字会拼在一起，其他符号两侧加空格；
 * # 不显示，遇到 ! 就停止。out 的最后会补 '\0'。
 */
tokenizer_success_code_t tokenizer_decode_tokens(
	const token_t* tokens,
	size_t n_tokens,
	char* out,
	size_t capacity
);

/*
 * 兼容项目原有的两个接口：
 * - translate_from_str_to_tokens 会自动补上 # 和 !，调用者需提供至少
 *   TOKENIZER_MAX_TOKENS 个 token_t。
 * - translate_from_tokens_to_str 从 tokens[0] 读到 !，调用者需提供至少
 *   TOKENIZER_MAX_TEXT_LEN 个 char。
 */
tokenizer_success_code_t translate_from_str_to_tokens(token_t* tokens, const char* str);

tokenizer_success_code_t translate_from_tokens_to_str(char* str, const token_t* tokens);

#endif
