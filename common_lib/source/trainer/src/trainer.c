#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "trainer.h"

#define TRAINER_MAX_SAMPLES 300000
#define TRAINER_MAX_THREADS 64
#define TRAINER_PI 3.14159265358979323846f

// 数据加载后的一项：完整 token 序列、长度及题目元数据
typedef struct
{
	token_t tokens[TRANSFORMER_MAX_SEQ_LEN];
	uint8_t length;
	uint8_t think_pos;
	uint8_t category;		// 两数题：0:+, 1:-, 2:*；多步题：3
	uint8_t operand_count;
}
train_sample_t;

typedef struct
{
	train_sample_t* samples;
	int* train_indices;
	int* test_indices;
	int sample_count;
	int train_count;
	int test_count;
}
train_dataset_t;

// 反向传播复用的中间缓冲区；全放在一个结构里，避免每个样本反复分配内存
struct trainer_scratch
{
	transformer_cache_t cache;
	float dlogits[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_VOCAB_SIZE];
	float d_final_ln_out[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_cur[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_mid[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_fc1_act[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_FF];
	float d_fc1_pre[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_FF];
	float d_ln_out[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_attn_concat[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float dq[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float dk[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float dv[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_qkv[TRANSFORMER_MAX_SEQ_LEN][3 * TRANSFORMER_D_MODEL];
	float d_ln1_out[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_prev[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float d_scores[TRANSFORMER_MAX_SEQ_LEN];
	float d_probs[TRANSFORMER_MAX_SEQ_LEN];
	float dxhat[TRANSFORMER_D_MODEL];
	uint64_t activation_units;
	uint64_t inactive_units;
};

// 评测时每个线程各自的计数器：两数 + - *，以及 3~5 个数的多步题
typedef struct
{
	int plus_correct;
	int minus_correct;
	int mul_correct;
	int multistep_correct;
	int plus_total;
	int minus_total;
	int mul_total;
	int multistep_total;
	int multi_correct_by_operands[6];
	int multi_total_by_operands[6];
}
eval_counts_t;

static void set_error(char* error, size_t capacity, const char* message)
{
	if (error != NULL && capacity > 0)
	{
		snprintf(error, capacity, "%s", message);
	}
}

// 返回单调递增的墙钟时间，用于报告训练耗时
static double wall_seconds(void)
{
#ifdef _WIN32
	// MinGW 的 C 运行库不一定提供 timespec_get，直接使用系统计时器
	return (double)GetTickCount() / 1000.0;
#else
	struct timespec now;
	timespec_get(&now, TIME_UTC);
	return (double)now.tv_sec + (double)now.tv_nsec * 1.0e-9;
#endif
}

// 独立的小随机数生成器：xorshift32
static uint32_t trainer_random(uint32_t* state)
{
	uint32_t x = *state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

// 复制出供本轮训练打乱顺序的索引数组，不修改测试集或原始索引
static void shuffle_indices(int* indices, int count, uint32_t* rng)
{
	for (int i = count - 1; i > 0; i--)
	{
		uint32_t value = trainer_random(rng);
		int j = (int)(value % (uint32_t)(i + 1));
		int temp = indices[i];
		indices[i] = indices[j];
		indices[j] = temp;
	}
}

// 对算式去掉空格后的字节串做稳定哈希，决定题目属于训练集还是测试集
static uint32_t problem_hash(const char* text, size_t length)
{
	uint32_t hash = 0;
	for (size_t i = 0; i < length; i++)
	{
		if (!isspace((unsigned char)text[i]))
		{
			hash = (hash * 131u + (unsigned char)text[i]) & 0xFFFFFFFFu;
		}
	}
	return hash;
}

// 解析原始算式（等号之前的部分）：2~5 个 0~99 的整数与 + - *，不允许括号和多余空格
static int parse_original_expression(
	const char* text,
	size_t length,
	int* values,
	char* operators,
	int* operand_count
)
{
	size_t position = 0;
	int count = 0;
	while (position < length)
	{
		if (count >= 5 || !isdigit((unsigned char)text[position]))
		{
			return 0;
		}
		int digits = 0;
		int value = 0;
		while (position < length && isdigit((unsigned char)text[position]))
		{
			if (digits >= 2)
			{
				return 0;
			}
			value = value * 10 + (text[position] - '0');
			digits++;
			position++;
		}
		values[count++] = value;
		if (position == length)
		{
			break;
		}
		// 规范格式必须是 " 运算符 "，三个字符缺一不可
		if (count >= 5 || position + 2 >= length || text[position] != ' '
			|| (text[position + 1] != '+' && text[position + 1] != '-'
				&& text[position + 1] != '*')
			|| text[position + 2] != ' ')
		{
			return 0;
		}
		operators[count - 1] = text[position + 1];
		position += 3;
		if (position >= length)
		{
			return 0;
		}
	}
	*operand_count = count;
	return count >= 2 && count <= 5;
}

// 把数值数组和运算符数组拼成规范算式，例如 "-5 - 4" 或 "1 + 2 * 3"
static int format_expression(
	const int* values,
	const char* operators,
	int operand_count,
	char* out,
	size_t capacity
)
{
	int written = snprintf(out, capacity, "%d", values[0]);
	if (written < 0 || (size_t)written >= capacity)
	{
		return 0;
	}
	size_t used = (size_t)written;
	for (int i = 0; i < operand_count - 1; i++)
	{
		written = snprintf(out + used, capacity - used, " %c %d", operators[i], values[i + 1]);
		if (written < 0 || used + (size_t)written >= capacity)
		{
			return 0;
		}
		used += (size_t)written;
	}
	return 1;
}

/*
 * 校验一条完整训练记录并把它编码成 token。
 * 合法格式：
 *   原始算式 = @ 原始算式 = 化简一步 = ... = 最终结果 $ 最终结果
 * 逐级化简规则与 generate_dataset.py 相同：先算最左边的 *；
 * 没有 * 时从最左边开始算 + 或 -；每步只能替换一个二元运算。
 * 所有操作数与中间整数都必须在 -99999~99999 内。
 */
static int parse_dataset_line(const char* line, train_sample_t* sample)
{
	const char* marker = strstr(line, " = @ ");
	if (marker == NULL)
	{
		return 0;
	}
	int values[5];
	char operators[4];
	int operand_count = 0;
	if (!parse_original_expression(
			line,
			(size_t)(marker - line),
			values,
			operators,
			&operand_count
		))
	{
		return 0;
	}

	char original[128];
	if (!format_expression(values, operators, operand_count, original, sizeof(original)))
	{
		return 0;
	}

	// 一边化简、一边重建整行；最后与原行逐字节比较，保证推理链每一步都正确
	char rebuilt[1024];
	int written = snprintf(rebuilt, sizeof(rebuilt), "%s = @ %s", original, original);
	if (written < 0 || (size_t)written >= sizeof(rebuilt))
	{
		return 0;
	}
	size_t used = (size_t)written;
	int current_values[5];
	char current_operators[4];
	memcpy(current_values, values, sizeof(values));
	memcpy(current_operators, operators, sizeof(operators));
	int current_count = operand_count;

	while (current_count > 1)
	{
		int index = 0;
		while (index < current_count - 1 && current_operators[index] != '*')
		{
			index++;
		}
		if (index == current_count - 1)
		{
			index = 0;
		}
		long long left = current_values[index];
		long long right = current_values[index + 1];
		long long result = 0;
		if (current_operators[index] == '+')
		{
			result = left + right;
		}
		else if (current_operators[index] == '-')
		{
			result = left - right;
		}
		else
		{
			result = left * right;
		}
		if (result < -99999 || result > 99999)
		{
			return 0;
		}
		current_values[index] = (int)result;
		for (int i = index + 1; i < current_count - 1; i++)
		{
			current_values[i] = current_values[i + 1];
		}
		for (int i = index; i < current_count - 2; i++)
		{
			current_operators[i] = current_operators[i + 1];
		}
		current_count--;

		char step[128];
		if (!format_expression(current_values, current_operators, current_count, step, sizeof(step)))
		{
			return 0;
		}
		written = snprintf(rebuilt + used, sizeof(rebuilt) - used, " = %s", step);
		if (written < 0 || used + (size_t)written >= sizeof(rebuilt))
		{
			return 0;
		}
		used += (size_t)written;
	}
	written = snprintf(
		rebuilt + used,
		sizeof(rebuilt) - used,
		" $ %d",
		current_values[0]
	);
	if (written < 0 || used + (size_t)written >= sizeof(rebuilt) || strcmp(rebuilt, line) != 0)
	{
		return 0;
	}

	size_t token_count = 0;
	token_t encoded[TOKENIZER_MAX_TOKENS];
	if (tokenizer_encode_text(rebuilt, encoded, TOKENIZER_MAX_TOKENS, &token_count) != TOKENIZER_SUCCESS
		|| token_count + 2 > TRANSFORMER_MAX_SEQ_LEN)
	{
		return 0;
	}

	memset(sample, 0, sizeof(*sample));
	sample->tokens[0] = TOKEN_START;
	memcpy(&sample->tokens[1], encoded, token_count * sizeof(token_t));
	sample->tokens[token_count + 1] = TOKEN_END;
	sample->length = (uint8_t)(token_count + 2);
	if (operand_count == 2)
	{
		sample->category = operators[0] == '+' ? 0 : (operators[0] == '-' ? 1 : 2);
	}
	else
	{
		sample->category = 3;
	}
	sample->operand_count = (uint8_t)operand_count;

	// 记录 @ 的位置，之后的所有位置才是要求模型预测的答案
	for (size_t i = 0; i < sample->length; i++)
	{
		if (sample->tokens[i] == TOKEN_THINK_OPEN)
		{
			sample->think_pos = (uint8_t)i;
			break;
		}
	}
	if (sample->think_pos == 0 || sample->think_pos + 1 >= sample->length)
	{
		return 0;
	}
	return 1;
}

// 读取并校验数据集，按稳定哈希留出 1/holdout_modulus 的题目用于测试
static int dataset_load(
	const char* path,
	int holdout_modulus,
	train_dataset_t* dataset,
	char* error,
	size_t error_capacity
)
{
	memset(dataset, 0, sizeof(*dataset));
	if (holdout_modulus < 2)
	{
		set_error(error, error_capacity, "holdout_modulus 必须不小于 2，否则没有训练数据");
		return -1;
	}

	FILE* file = fopen(path, "rb");
	if (file == NULL)
	{
		snprintf(error, error_capacity, "无法打开数据集：%s", path);
		return -1;
	}
	dataset->samples = calloc(TRAINER_MAX_SAMPLES, sizeof(train_sample_t));
	dataset->train_indices = calloc(TRAINER_MAX_SAMPLES, sizeof(int));
	dataset->test_indices = calloc(TRAINER_MAX_SAMPLES, sizeof(int));
	if (dataset->samples == NULL || dataset->train_indices == NULL || dataset->test_indices == NULL)
	{
		fclose(file);
		set_error(error, error_capacity, "内存不足，无法加载数据集");
		return -1;
	}

	char buffer[512];
	while (fgets(buffer, sizeof(buffer), file) != NULL)
	{
		// 去掉换行和首尾空白，保留原有 UTF-8 字节
		size_t length = strlen(buffer);
		while (length > 0 && isspace((unsigned char)buffer[length - 1]))
		{
			buffer[--length] = '\0';
		}
		char* line = buffer;
		while (*line != '\0' && isspace((unsigned char)*line))
		{
			line++;
		}
		if (*line == '\0' || strncmp(line, "//", 2) == 0)
		{
			continue;
		}

		train_sample_t sample;
		if (!parse_dataset_line(line, &sample))
		{
			continue;
		}
		if (dataset->sample_count >= TRAINER_MAX_SAMPLES)
		{
			break;
		}
		// 哈希只看题目原始算式（@ 之前）并忽略空格：
		// 同一个题目的所有推理步骤属于同一侧，不能把步骤拆进训练集和测试集
		const char* marker = strstr(line, " = @ ");
		uint32_t bucket = problem_hash(line, (size_t)(marker - line));
		int sample_index = dataset->sample_count++;
		dataset->samples[sample_index] = sample;
		if (bucket % (uint32_t)holdout_modulus == 0)
		{
			dataset->test_indices[dataset->test_count++] = sample_index;
		}
		else
		{
			dataset->train_indices[dataset->train_count++] = sample_index;
		}
	}
	fclose(file);

	if (dataset->sample_count == 0)
	{
		set_error(error, error_capacity, "数据集中没有合法的算式");
		return -1;
	}

	if (dataset->train_count == 0 || dataset->test_count == 0)
	{
		set_error(error, error_capacity, "当前留出比例使训练集或测试集为空");
		return -1;
	}
	return 0;
}

static void dataset_free(train_dataset_t* dataset)
{
	free(dataset->samples);
	free(dataset->train_indices);
	free(dataset->test_indices);
	memset(dataset, 0, sizeof(*dataset));
}

// 创建一个线程独占的反向传播工作区
trainer_scratch_t* trainer_scratch_create(void)
{
	return (trainer_scratch_t*)calloc(1, sizeof(trainer_scratch_t));
}

void trainer_scratch_destroy(trainer_scratch_t* scratch)
{
	free(scratch);
}

// 给定输出梯度 dy、归一化输入 xhat 和 rstd，求输入梯度并累加 gamma/beta 梯度
static void layer_norm_backward(
	const float* dy,
	size_t token_count,
	const float* xhat,
	const float* rstd,
	const float* gamma,
	float* dgamma,
	float* dbeta,
	float* dx,
	trainer_scratch_t* scratch
)
{
	for (size_t t = 0; t < token_count; t++)
	{
		const float* dy_row = dy + t * TRANSFORMER_D_MODEL;
		const float* xhat_row = xhat + t * TRANSFORMER_D_MODEL;
		float* dx_row = dx + t * TRANSFORMER_D_MODEL;
		float sum_dxhat = 0.0f;
		float sum_dxhat_xhat = 0.0f;

		// 第一步：链式法则得到 dxhat，同时累加可学习参数 gamma、beta 的梯度
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			float value = dy_row[d] * gamma[d];
			scratch->dxhat[d] = value;
			sum_dxhat += value;
			sum_dxhat_xhat += value * xhat_row[d];
			dgamma[d] += dy_row[d] * xhat_row[d];
			dbeta[d] += dy_row[d];
		}

		// 第二步：LayerNorm 的输入梯度
		float inv_d = 1.0f / (float)TRANSFORMER_D_MODEL;
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			dx_row[d] = rstd[t] * (
				scratch->dxhat[d] - sum_dxhat * inv_d - xhat_row[d] * sum_dxhat_xhat * inv_d
			);
		}
	}
}

// 线性层输入梯度：dx[t][i] = sum_o dy[t][o] * W[o][i]
static void linear_backward_input(
	const float* dy,
	const float* weight,
	size_t token_count,
	size_t out_dim,
	size_t in_dim,
	float* dx
)
{
	memset(dx, 0, token_count * in_dim * sizeof(float));
	for (size_t t = 0; t < token_count; t++)
	{
		const float* dy_row = dy + t * out_dim;
		float* dx_row = dx + t * in_dim;
		for (size_t o = 0; o < out_dim; o++)
		{
			float gradient = dy_row[o];
			const float* weight_row = weight + o * in_dim;
			for (size_t i = 0; i < in_dim; i++)
			{
				dx_row[i] += gradient * weight_row[i];
			}
		}
	}
}

// 线性层权重和偏置梯度：dW[o][i] += sum_t dy[t][o] * x[t][i]
static void linear_backward_weight_bias(
	const float* dy,
	const float* x,
	size_t token_count,
	size_t out_dim,
	size_t in_dim,
	float* dweight,
	float* dbias
)
{
	for (size_t t = 0; t < token_count; t++)
	{
		const float* dy_row = dy + t * out_dim;
		const float* x_row = x + t * in_dim;
		for (size_t o = 0; o < out_dim; o++)
		{
			float gradient = dy_row[o];
			dbias[o] += gradient;
			float* dweight_row = dweight + o * in_dim;
			for (size_t i = 0; i < in_dim; i++)
			{
				dweight_row[i] += gradient * x_row[i];
			}
		}
	}
}

// 对缓存的 Q、K、V 和注意力概率反向传播，得到 dq、dk、dv
static void attention_backward(
	size_t layer_index,
	size_t token_count,
	transformer_cache_t* cache,
	trainer_scratch_t* scratch
)
{
	memset(scratch->dq, 0, sizeof(scratch->dq));
	memset(scratch->dk, 0, sizeof(scratch->dk));
	memset(scratch->dv, 0, sizeof(scratch->dv));
	float scale = 1.0f / sqrtf((float)TRANSFORMER_HEAD_DIM);

	for (size_t head = 0; head < TRANSFORMER_N_HEADS; head++)
	{
		size_t offset = head * TRANSFORMER_HEAD_DIM;
		for (size_t i = 0; i < token_count; i++)
		{
			float* probs = cache->attention_probs[layer_index][head][i];
			const float* d_concat = scratch->d_attn_concat[i] + offset;

			// 对每个可见位置 j，先算 d(probs[j]) = d_out_i · V_j
			for (size_t j = 0; j <= i; j++)
			{
				float sum = 0.0f;
				for (size_t d = 0; d < TRANSFORMER_HEAD_DIM; d++)
				{
					sum += d_concat[d] * cache->value[layer_index][j][offset + d];
				}
				scratch->d_probs[j] = sum;
			}

			// softmax 的反向公式：d_scores[j] = p[j] * (d_probs[j] - sum_k p[k]*d_probs[k])
			float weighted_sum = 0.0f;
			for (size_t j = 0; j <= i; j++)
			{
				weighted_sum += probs[j] * scratch->d_probs[j];
			}
			for (size_t j = 0; j <= i; j++)
			{
				scratch->d_scores[j] = probs[j] * (scratch->d_probs[j] - weighted_sum) * scale;
			}

			// 把分数梯度传回 Q、K；把概率梯度传回 V
			for (size_t j = 0; j <= i; j++)
			{
				float ds = scratch->d_scores[j];
				float dp = probs[j];
				for (size_t d = 0; d < TRANSFORMER_HEAD_DIM; d++)
				{
					scratch->dq[i][offset + d] += ds * cache->key[layer_index][j][offset + d];
					scratch->dk[j][offset + d] += ds * cache->query[layer_index][i][offset + d];
					scratch->dv[j][offset + d] += dp * d_concat[d];
				}
			}
		}
	}
}

// 前馈激活的导数：ReLU 在 0 处取 0，Softplus'(x)=sigmoid(beta*x)
static float activation_derivative(float preactivation, float softplus_beta)
{
	if (softplus_beta <= 0.0f)
	{
		return preactivation > 0.0f ? 1.0f : 0.0f;
	}
	float z = softplus_beta * preactivation;
	if (z >= 0.0f)
	{
		return 1.0f / (1.0f + expf(-z));
	}
	float exponential = expf(z);
	return exponential / (1.0f + exponential);
}

/*
 * 一步完整的反向传播。方向与 transformer_forward 相反：
 *   交叉熵 -> 输出投影 -> 最终层归一化 -> 各层（前馈、注意力、层归一化）-> 嵌入
 */
float trainer_loss_and_grad(
	const transformer_model_t* model,
	const token_t* tokens,
	size_t n_tokens,
	trainer_scratch_t* scratch,
	float softplus_beta,
	float grad_scale,
	transformer_model_t* gradient
)
{
	if (model == NULL || tokens == NULL || scratch == NULL || gradient == NULL
		|| n_tokens < 2 || n_tokens > TRANSFORMER_MAX_SEQ_LEN)
	{
		return 0.0f;
	}

	// 找到推理段起点 @；只对 @ 之后的 token 计算损失
	size_t think_pos = 0;
	while (think_pos < n_tokens && tokens[think_pos] != TOKEN_THINK_OPEN)
	{
		think_pos++;
	}
	if (think_pos + 1 >= n_tokens)
	{
		return 0.0f;
	}

	transformer_forward(model, tokens, n_tokens, &scratch->cache, softplus_beta);
	// 统计每个前馈单元在当前 batch 中的“不活跃”比例（导数 < 0.01）
	for (size_t l = 0; l < TRANSFORMER_N_LAYERS; l++)
	{
		for (size_t t = 0; t < n_tokens; t++)
		{
			for (size_t f = 0; f < TRANSFORMER_D_FF; f++)
			{
				float pre = scratch->cache.fc1_pre[l][t][f];
				float derivative = activation_derivative(pre, softplus_beta);
				scratch->activation_units++;
				if (derivative < 0.01f)
				{
					scratch->inactive_units++;
				}
			}
		}
	}
	memset(scratch->dlogits, 0, sizeof(scratch->dlogits));
	float loss_sum = 0.0f;

	// 交叉熵：softmax 后取正确词元的负对数概率；其梯度是 (prob - one_hot)
	for (size_t t = think_pos; t + 1 < n_tokens; t++)
	{
		float maximum = scratch->cache.logits[t][0];
		for (size_t v = 1; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			if (scratch->cache.logits[t][v] > maximum)
			{
				maximum = scratch->cache.logits[t][v];
			}
		}
		float denominator = 0.0f;
		float probabilities[TRANSFORMER_VOCAB_SIZE];
		for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			probabilities[v] = expf(scratch->cache.logits[t][v] - maximum);
			denominator += probabilities[v];
		}
		for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			probabilities[v] /= denominator;
		}

		token_t target = tokens[t + 1];
		loss_sum += -logf(probabilities[target] + 1.0e-9f);
		for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			scratch->dlogits[t][v] = (
				probabilities[v] - (v == target ? 1.0f : 0.0f)
			) * grad_scale;
		}
	}

	// 输出权重与 token_embedding 共享：一条梯度去往隐状态，另一条去往嵌入表
	memset(scratch->d_final_ln_out, 0, sizeof(scratch->d_final_ln_out));
	for (size_t t = 0; t < n_tokens; t++)
	{
		for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			float g = scratch->dlogits[t][v];
			if (g == 0.0f)
			{
				continue;
			}
			const float* embedding = model->token_embedding[v];
			float* gradient_embedding = gradient->token_embedding[v];
			for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
			{
				scratch->d_final_ln_out[t][d] += g * embedding[d];
				gradient_embedding[d] += g * scratch->cache.final_ln_out[t][d];
			}
		}
	}

	// 最终层归一化的反向传播
	layer_norm_backward(
		&scratch->d_final_ln_out[0][0],
		n_tokens,
		&scratch->cache.final_ln_xhat[0][0],
		scratch->cache.final_ln_rstd,
		model->final_ln_gamma,
		gradient->final_ln_gamma,
		gradient->final_ln_beta,
		&scratch->d_cur[0][0],
		scratch
	);

	// 从最后一层向前逐层传播
	for (size_t l = TRANSFORMER_N_LAYERS; l-- > 0;)
	{
		const transformer_layer_t* layer = &model->layer[l];
		transformer_layer_t* gradient_layer = &gradient->layer[l];

		// 前馈网络第二层：D_FF -> D
		linear_backward_weight_bias(
			&scratch->d_cur[0][0],
			&scratch->cache.fc1_act[l][0][0],
			n_tokens,
			TRANSFORMER_D_MODEL,
			TRANSFORMER_D_FF,
			&gradient_layer->w_fc2[0][0],
			gradient_layer->b_fc2
		);
		linear_backward_input(
			&scratch->d_cur[0][0],
			&layer->w_fc2[0][0],
			n_tokens,
			TRANSFORMER_D_MODEL,
			TRANSFORMER_D_FF,
			&scratch->d_fc1_act[0][0]
		);

		// ReLU 或 Softplus 的导数；Softplus 的梯度不会在负区间完全变成 0
		for (size_t t = 0; t < n_tokens; t++)
		{
			for (size_t f = 0; f < TRANSFORMER_D_FF; f++)
			{
				float derivative = activation_derivative(
					scratch->cache.fc1_pre[l][t][f],
					softplus_beta
				);
				scratch->d_fc1_pre[t][f] = scratch->d_fc1_act[t][f] * derivative;
			}
		}

		// 前馈网络第一层：D -> D_FF
		linear_backward_weight_bias(
			&scratch->d_fc1_pre[0][0],
			&scratch->cache.ln2_out[l][0][0],
			n_tokens,
			TRANSFORMER_D_FF,
			TRANSFORMER_D_MODEL,
			&gradient_layer->w_fc1[0][0],
			gradient_layer->b_fc1
		);
		linear_backward_input(
			&scratch->d_fc1_pre[0][0],
			&layer->w_fc1[0][0],
			n_tokens,
			TRANSFORMER_D_FF,
			TRANSFORMER_D_MODEL,
			&scratch->d_ln_out[0][0]
		);

		// 第二个层归一化；残差连接会把梯度一分为二，所以还要加回 d_cur
		layer_norm_backward(
			&scratch->d_ln_out[0][0],
			n_tokens,
			&scratch->cache.ln2_xhat[l][0][0],
			scratch->cache.ln2_rstd[l],
			layer->ln2_gamma,
			gradient_layer->ln2_gamma,
			gradient_layer->ln2_beta,
			&scratch->d_mid[0][0],
			scratch
		);
		for (size_t t = 0; t < n_tokens; t++)
		{
			for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
			{
				scratch->d_mid[t][d] += scratch->d_cur[t][d];
			}
		}

		// 注意力输出投影
		linear_backward_weight_bias(
			&scratch->d_mid[0][0],
			&scratch->cache.attention_concat[l][0][0],
			n_tokens,
			TRANSFORMER_D_MODEL,
			TRANSFORMER_D_MODEL,
			&gradient_layer->w_o[0][0],
			gradient_layer->b_o
		);
		linear_backward_input(
			&scratch->d_mid[0][0],
			&layer->w_o[0][0],
			n_tokens,
			TRANSFORMER_D_MODEL,
			TRANSFORMER_D_MODEL,
			&scratch->d_attn_concat[0][0]
		);

		// 多头注意力本身，以及由 Q、K、V 拼回投影前的梯度
		attention_backward(l, n_tokens, &scratch->cache, scratch);
		for (size_t t = 0; t < n_tokens; t++)
		{
			for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
			{
				scratch->d_qkv[t][d] = scratch->dq[t][d];
				scratch->d_qkv[t][TRANSFORMER_D_MODEL + d] = scratch->dk[t][d];
				scratch->d_qkv[t][2 * TRANSFORMER_D_MODEL + d] = scratch->dv[t][d];
			}
		}

		// QKV 投影权重梯度，以及传回该层输入的梯度
		linear_backward_weight_bias(
			&scratch->d_qkv[0][0],
			&scratch->cache.ln1_out[l][0][0],
			n_tokens,
			3 * TRANSFORMER_D_MODEL,
			TRANSFORMER_D_MODEL,
			&gradient_layer->w_qkv[0][0],
			gradient_layer->b_qkv
		);
		linear_backward_input(
			&scratch->d_qkv[0][0],
			&layer->w_qkv[0][0],
			n_tokens,
			3 * TRANSFORMER_D_MODEL,
			TRANSFORMER_D_MODEL,
			&scratch->d_ln1_out[0][0]
		);

		// 第一个层归一化；注意力分支的残差也要加上来自上面分支的 d_mid
		layer_norm_backward(
			&scratch->d_ln1_out[0][0],
			n_tokens,
			&scratch->cache.ln1_xhat[l][0][0],
			scratch->cache.ln1_rstd[l],
			layer->ln1_gamma,
			gradient_layer->ln1_gamma,
			gradient_layer->ln1_beta,
			&scratch->d_prev[0][0],
			scratch
		);
		for (size_t t = 0; t < n_tokens; t++)
		{
			for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
			{
				scratch->d_cur[t][d] = scratch->d_mid[t][d] + scratch->d_prev[t][d];
			}
		}
	}

	// 最后把残差主干上的梯度写回词嵌入表和位置嵌入表
	for (size_t t = 0; t < n_tokens; t++)
	{
		token_t token = tokens[t];
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			float g = scratch->d_cur[t][d];
			gradient->token_embedding[token][d] += g;
			gradient->position_embedding[t][d] += g;
		}
	}

	return loss_sum;
}

// 贪心生成一条样本的续写，返回是否恰好生成到结束符并与参考答案完全一致
static int greedy_match(
	const transformer_model_t* model,
	const train_sample_t* sample,
	transformer_cache_t* cache,
	float softplus_beta
)
{
	token_t work[TRANSFORMER_MAX_SEQ_LEN];
	size_t length = (size_t)sample->think_pos + 1;
	memcpy(work, sample->tokens, length * sizeof(token_t));
	size_t generated = 0;
	int reached_end = 0;

	while (length < TRANSFORMER_MAX_SEQ_LEN)
	{
		transformer_forward(model, work, length, cache, softplus_beta);
		const float* logits = cache->logits[length - 1];
		size_t best = 0;
		for (size_t v = 1; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			if (logits[v] > logits[best])
			{
				best = v;
			}
		}
		work[length++] = (token_t)best;
		generated++;
		if (best == TOKEN_END)
		{
			reached_end = 1;
			break;
		}
	}

	size_t expected = (size_t)sample->length - sample->think_pos - 1;
	return reached_end && generated == expected
		&& memcmp(&work[length - generated], &sample->tokens[sample->think_pos + 1], generated * sizeof(token_t)) == 0;
}

// 在测试集上贪心生成，分别统计两数 + - * 和 3~5 数多步题的整题正确率
static void evaluate_dataset(
	const transformer_model_t* model,
	const train_dataset_t* dataset,
	int threads,
	float softplus_beta,
	eval_counts_t* result
)
{
	memset(result, 0, sizeof(*result));
	int count = dataset->test_count;
	transformer_cache_t* caches = calloc((size_t)threads, sizeof(transformer_cache_t));
	eval_counts_t* local = calloc((size_t)threads, sizeof(eval_counts_t));
	if (caches == NULL || local == NULL)
	{
		free(caches);
		free(local);
		return;
	}

#ifdef _OPENMP
	#pragma omp parallel num_threads(threads)
#endif
	{
#ifdef _OPENMP
		int tid = omp_get_thread_num();
#else
		int tid = 0;
#endif
		eval_counts_t* mine = &local[tid];
#ifdef _OPENMP
		#pragma omp for schedule(static)
#endif
		for (int i = 0; i < count; i++)
		{
			const train_sample_t* sample = &dataset->samples[dataset->test_indices[i]];
			int correct = greedy_match(model, sample, &caches[tid], softplus_beta);
			if (sample->category == 0)
			{
				mine->plus_total++;
				mine->plus_correct += correct;
			}
			else if (sample->category == 1)
			{
				mine->minus_total++;
				mine->minus_correct += correct;
			}
			else if (sample->category == 2)
			{
				mine->mul_total++;
				mine->mul_correct += correct;
			}
			else
			{
				mine->multistep_total++;
				mine->multistep_correct += correct;
				int operands = sample->operand_count;
				if (operands >= 3 && operands <= 5)
				{
					mine->multi_total_by_operands[operands]++;
					mine->multi_correct_by_operands[operands] += correct;
				}
			}
		}
	}

	for (int i = 0; i < threads; i++)
	{
		result->plus_correct += local[i].plus_correct;
		result->minus_correct += local[i].minus_correct;
		result->mul_correct += local[i].mul_correct;
		result->multistep_correct += local[i].multistep_correct;
		result->plus_total += local[i].plus_total;
		result->minus_total += local[i].minus_total;
		result->mul_total += local[i].mul_total;
		result->multistep_total += local[i].multistep_total;
		for (int operands = 3; operands <= 5; operands++)
		{
			result->multi_correct_by_operands[operands] += local[i].multi_correct_by_operands[operands];
			result->multi_total_by_operands[operands] += local[i].multi_total_by_operands[operands];
		}
	}
	free(caches);
	free(local);
}

// OneCycle 学习率：前 8% 步数从 max_lr/25 升温到 max_lr，随后余弦下降到极小值
static float one_cycle_learning_rate(
	float max_lr,
	int step,
	int total_steps,
	int warmup_steps
)
{
	float initial = max_lr / 25.0f;
	float final_minimum = max_lr / 10000.0f;
	if (step < warmup_steps)
	{
		float progress = (float)step / (float)warmup_steps;
		return initial + (max_lr - initial) * 0.5f * (1.0f - cosf(TRAINER_PI * progress));
	}
	int decay_steps = total_steps - warmup_steps;
	float progress = decay_steps > 0
		? (float)(step - warmup_steps) / (float)decay_steps
		: 1.0f;
	if (progress > 1.0f)
	{
		progress = 1.0f;
	}
	return final_minimum + (max_lr - final_minimum) * 0.5f * (1.0f + cosf(TRAINER_PI * progress));
}

// Softplus beta 退火：随训练步数从 start 几何增长到 end，起点更平滑，终点逼近 ReLU
static float annealed_softplus_beta(
	float start,
	float end,
	int step,
	int total_steps
)
{
	if (start <= 0.0f)
	{
		return 0.0f;
	}
	if (total_steps <= 1)
	{
		return start;
	}
	float progress = (float)step / (float)(total_steps - 1);
	if (progress < 0.0f)
	{
		progress = 0.0f;
	}
	if (progress > 1.0f)
	{
		progress = 1.0f;
	}
	return start * powf(end / start, progress);
}

// 取得本机可用的 OpenMP 线程数；没有 OpenMP 时退回单线程
static int default_threads(void)
{
#ifdef _OPENMP
	return omp_get_max_threads();
#else
	return 1;
#endif
}

void trainer_config_default(train_config_t* config)
{
	memset(config, 0, sizeof(*config));
	config->dataset_path = "input/stage0_onedigit_threes.txt";
	config->model_path = "output/model.bin";
	config->log_path = "output/training_log.csv";
	config->best_model_path = NULL;
	config->init_model_path = NULL;
	config->activation = -1;
	config->softplus_beta_start = -1.0f;
	config->softplus_beta_end = 32.0f;
	config->epochs = 80;
	config->batch_size = 128;
	config->learning_rate = 0.001f;
	config->weight_decay = 0.01f;
	config->holdout_modulus = 100;
	config->eval_every = 10;
	config->threads = 0;
	config->seed = 2026;
}

int trainer_run(const train_config_t* config)
{
	if (config == NULL || config->epochs <= 0 || config->batch_size <= 0
		|| config->holdout_modulus < 2 || config->learning_rate <= 0.0f
		|| config->activation < -1 || config->activation > 1
		|| (config->activation == 1 && config->softplus_beta_start == 0.0f)
		|| config->softplus_beta_end <= 0.0f)
	{
		fprintf(stderr, "训练参数不合法，请检查 epochs、batch_size、学习率和 holdout_modulus。\n");
		return 1;
	}

	int threads = config->threads > 0 ? config->threads : default_threads();
	if (threads < 1)
	{
		threads = 1;
	}
	if (threads > TRAINER_MAX_THREADS)
	{
		threads = TRAINER_MAX_THREADS;
	}
#ifdef _OPENMP
	omp_set_num_threads(threads);
#endif

	char error[512] = "";
	train_dataset_t dataset;
	if (dataset_load(config->dataset_path, config->holdout_modulus, &dataset, error, sizeof(error)) != 0)
	{
		fprintf(stderr, "加载数据集失败：%s\n", error);
		return 1;
	}

	transformer_model_t* model = calloc(1, sizeof(transformer_model_t));
	transformer_model_t* gradient_sum = calloc(1, sizeof(transformer_model_t));
	transformer_model_t* adam_m = calloc(1, sizeof(transformer_model_t));
	transformer_model_t* adam_v = calloc(1, sizeof(transformer_model_t));
	transformer_model_t* thread_gradients = calloc((size_t)threads, sizeof(transformer_model_t));
	trainer_scratch_t* scratches = calloc((size_t)threads, sizeof(trainer_scratch_t));
	double* thread_losses = calloc((size_t)threads, sizeof(double));
	int* shuffled = malloc((size_t)dataset.train_count * sizeof(int));
	FILE* log_file = NULL;
	if (model == NULL || gradient_sum == NULL || adam_m == NULL || adam_v == NULL
		|| thread_gradients == NULL || scratches == NULL || thread_losses == NULL || shuffled == NULL)
	{
		fprintf(stderr, "内存不足，无法开始训练。\n");
		free(model);
		free(gradient_sum);
		free(adam_m);
		free(adam_v);
		free(thread_gradients);
		free(scratches);
		free(thread_losses);
		free(shuffled);
		dataset_free(&dataset);
		return 1;
	}

	if (config->log_path != NULL)
	{
		log_file = fopen(config->log_path, "wb");
		if (log_file == NULL)
		{
			fprintf(stderr, "无法打开训练日志：%s\n", config->log_path);
			free(model);
			free(gradient_sum);
			free(adam_m);
			free(adam_v);
			free(thread_gradients);
			free(scratches);
			free(thread_losses);
			free(shuffled);
			dataset_free(&dataset);
			return 1;
		}
		fprintf(
			log_file,
			"epoch,train_loss,learning_rate,softplus_beta,elapsed_seconds,inactive_percent,"
			"test_exact,test_total,"
			"plus_correct,plus_total,minus_correct,minus_total,mul_correct,mul_total,"
			"multistep_correct,multistep_total\n"
		);
	}

	int train_multistep = 0;
	int test_multistep = 0;
	for (int i = 0; i < dataset.train_count; i++)
	{
		train_multistep += dataset.samples[dataset.train_indices[i]].category == 3;
	}
	for (int i = 0; i < dataset.test_count; i++)
	{
		test_multistep += dataset.samples[dataset.test_indices[i]].category == 3;
	}
	printf(
		"设备：%d 个线程；模型参数量：%d；序列上限：%d\n"
		"训练题：%d（两数 %d，多步 %d）；测试题：%d（两数 %d，多步 %d；留出模数 %d，不参与训练）\n",
		threads,
		TRANSFORMER_PARAMETER_COUNT,
		TRANSFORMER_MAX_SEQ_LEN,
		dataset.train_count,
		dataset.train_count - train_multistep,
		train_multistep,
		dataset.test_count,
		dataset.test_count - test_multistep,
		test_multistep,
		config->holdout_modulus
	);
	fflush(stdout);

	int resolved_activation = config->activation;
	float resolved_beta_start = config->softplus_beta_start;
	float resolved_beta_end = config->softplus_beta_end;
	int loaded_activation = TRANSFORMER_ACTIVATION_RELU;
	float loaded_beta = 0.0f;
	if (config->init_model_path != NULL)
	{
		char load_error[256] = "";
		if (transformer_model_load(
				model,
				config->init_model_path,
				&loaded_activation,
				&loaded_beta,
				load_error,
				sizeof(load_error)
			) != 0)
		{
			fprintf(stderr, "初始化模型失败：%s\n", load_error);
			free(model);
			free(gradient_sum);
			free(adam_m);
			free(adam_v);
			free(thread_gradients);
			free(scratches);
			free(thread_losses);
			free(shuffled);
			if (log_file != NULL)
			{
				fclose(log_file);
			}
			dataset_free(&dataset);
			return 1;
		}
		printf("从已有权重继续训练：%s\n", config->init_model_path);
	}
	else
	{
		transformer_model_init_random(model, config->seed);
	}
	if (resolved_activation < 0)
	{
		resolved_activation = config->init_model_path != NULL
			? loaded_activation
			: TRANSFORMER_ACTIVATION_RELU;
	}
	if (resolved_activation == TRANSFORMER_ACTIVATION_SOFTPLUS)
	{
		if (resolved_beta_start < 0.0f)
		{
			resolved_beta_start = (config->init_model_path != NULL
				&& loaded_activation == TRANSFORMER_ACTIVATION_SOFTPLUS
				&& loaded_beta > 0.0f)
				? loaded_beta
				: 1.0f;
		}
		printf(
			"激活方式：Softplus，beta 退火 %.3g -> %.3g（随训练步数几何增长，逐步逼近 ReLU）\n",
			(double)resolved_beta_start,
			(double)resolved_beta_end
		);
	}
	else
	{
		resolved_beta_start = 0.0f;
		resolved_beta_end = 0.0f;
		printf("激活方式：ReLU\n");
	}
	int steps_per_epoch = (dataset.train_count + config->batch_size - 1) / config->batch_size;
	int total_steps = config->epochs * steps_per_epoch;
	int warmup_steps = total_steps * 8 / 100;
	if (warmup_steps < 1)
	{
		warmup_steps = 1;
	}

	const float beta1 = 0.9f;
	const float beta2 = 0.999f;
	const float adam_epsilon = 1.0e-8f;
	float beta1_power = 1.0f;
	float beta2_power = 1.0f;
	float max_gradient_norm = 1.0f;
	uint32_t shuffle_rng = config->seed ^ 0xA5A5A5A5u;
	if (shuffle_rng == 0)
	{
		shuffle_rng = 0x9E3779B9u;
	}

	double started = wall_seconds();
	int global_step = 0;
	eval_counts_t last_eval;
	memset(&last_eval, 0, sizeof(last_eval));
	int last_eval_epoch = 0;
	int exit_code = 0;
	float last_beta = 0.0f;
	double best_eval_accuracy = -1.0;

	for (int epoch = 1; epoch <= config->epochs; epoch++)
	{
		memcpy(shuffled, dataset.train_indices, (size_t)dataset.train_count * sizeof(int));
		shuffle_indices(shuffled, dataset.train_count, &shuffle_rng);
		double epoch_loss = 0.0;
		int epoch_targets = 0;
		float epoch_learning_rate = 0.0f;
		float epoch_beta = 0.0f;
		uint64_t epoch_units = 0;
		uint64_t epoch_inactive = 0;

		for (int start = 0; start < dataset.train_count; start += config->batch_size)
		{
			int batch_count = dataset.train_count - start;
			if (batch_count > config->batch_size)
			{
				batch_count = config->batch_size;
			}
			int total_targets = 0;
			for (int p = 0; p < batch_count; p++)
			{
				const train_sample_t* sample = &dataset.samples[shuffled[start + p]];
				total_targets += (int)sample->length - (int)sample->think_pos - 1;
			}
			if (total_targets <= 0)
			{
				continue;
			}
			float grad_scale = 1.0f / (float)total_targets;
			double batch_loss = 0.0;
			float step_beta = resolved_activation == TRANSFORMER_ACTIVATION_SOFTPLUS
				? annealed_softplus_beta(
					resolved_beta_start,
					resolved_beta_end,
					global_step,
					total_steps
				)
				: 0.0f;
			epoch_beta = step_beta;

#ifdef _OPENMP
			#pragma omp parallel num_threads(threads)
#endif
			{
#ifdef _OPENMP
				int tid = omp_get_thread_num();
#else
				int tid = 0;
#endif
				transformer_model_t* local_gradient = &thread_gradients[tid];
				memset(local_gradient, 0, sizeof(*local_gradient));
				scratches[tid].activation_units = 0;
				scratches[tid].inactive_units = 0;
				double local_loss = 0.0;
#ifdef _OPENMP
				#pragma omp for schedule(static)
#endif
				for (int p = 0; p < batch_count; p++)
				{
					const train_sample_t* sample = &dataset.samples[shuffled[start + p]];
					local_loss += (double)trainer_loss_and_grad(
						model,
						sample->tokens,
						sample->length,
						&scratches[tid],
						step_beta,
						grad_scale,
						local_gradient
					);
				}
				thread_losses[tid] = local_loss;
			}

			for (int tid = 0; tid < threads; tid++)
			{
				batch_loss += thread_losses[tid];
				epoch_units += scratches[tid].activation_units;
				epoch_inactive += scratches[tid].inactive_units;
			}
			// 把各线程的梯度加起来，得到整个 batch 的平均损失对应梯度
			float* destination = (float*)gradient_sum;
			memset(gradient_sum, 0, sizeof(*gradient_sum));
			for (int tid = 0; tid < threads; tid++)
			{
				const float* source = (const float*)&thread_gradients[tid];
				for (int i = 0; i < TRANSFORMER_PARAMETER_COUNT; i++)
				{
					destination[i] += source[i];
				}
			}

			// 全局梯度范数裁剪，防止偶尔的过大更新破坏训练
			double norm_squared = 0.0;
			for (int i = 0; i < TRANSFORMER_PARAMETER_COUNT; i++)
			{
				float g = destination[i];
				norm_squared += (double)g * (double)g;
			}
			double norm = sqrt(norm_squared);
			if (norm > (double)max_gradient_norm)
			{
				float scale = (float)((double)max_gradient_norm / (norm + 1.0e-12));
				for (int i = 0; i < TRANSFORMER_PARAMETER_COUNT; i++)
				{
					destination[i] *= scale;
				}
			}

			float lr = one_cycle_learning_rate(config->learning_rate, global_step, total_steps, warmup_steps);
			epoch_learning_rate = lr;
			beta1_power *= beta1;
			beta2_power *= beta2;
			float bias_correction1 = 1.0f / (1.0f - beta1_power);
			float bias_correction2 = 1.0f / (1.0f - beta2_power);
			float* parameters = (float*)model;
			float* first_moment = (float*)adam_m;
			float* second_moment = (float*)adam_v;

			// AdamW 更新；权重衰减是解耦的，不混进梯度里
			for (int i = 0; i < TRANSFORMER_PARAMETER_COUNT; i++)
			{
				float g = destination[i];
				first_moment[i] = beta1 * first_moment[i] + (1.0f - beta1) * g;
				second_moment[i] = beta2 * second_moment[i] + (1.0f - beta2) * g * g;
				float m_hat = first_moment[i] * bias_correction1;
				float v_hat = second_moment[i] * bias_correction2;
				parameters[i] -= lr * config->weight_decay * parameters[i];
				parameters[i] -= lr * m_hat / (sqrtf(v_hat) + adam_epsilon);
			}

			// batch_loss 已是一个 batch 的损失总和，等全部 batch 结束再除以总 token 数
			epoch_loss += batch_loss;
			epoch_targets += total_targets;
			global_step++;
		}

		double loss_value = epoch_targets > 0 ? epoch_loss / (double)epoch_targets : 0.0;
		double inactive_percent = epoch_units > 0
			? 100.0 * (double)epoch_inactive / (double)epoch_units
			: 0.0;
		last_beta = epoch_beta;
		double elapsed = wall_seconds() - started;
		if (!isfinite(loss_value))
		{
			fprintf(stderr, "训练在第 %d 轮出现非有限损失，已停止。\n", epoch);
			exit_code = 1;
			break;
		}

		// 每轮都保存快照；评测可能很慢或训练可能被中断，权重不能等到最后才落盘
		char snapshot_error[256] = "";
		if (transformer_model_save(
				model,
				config->model_path,
				resolved_activation,
				last_beta,
				snapshot_error,
				sizeof(snapshot_error)
			) != 0)
		{
			fprintf(stderr, "保存轮次快照失败：%s\n", snapshot_error);
			exit_code = 1;
			break;
		}

		int should_evaluate = (epoch == config->epochs)
			|| (config->eval_every > 0 && epoch % config->eval_every == 0);
		if (should_evaluate)
		{
			evaluate_dataset(model, &dataset, threads, epoch_beta, &last_eval);
			last_eval_epoch = epoch;
			int correct = last_eval.plus_correct + last_eval.minus_correct
				+ last_eval.mul_correct + last_eval.multistep_correct;
			int total = last_eval.plus_total + last_eval.minus_total
				+ last_eval.mul_total + last_eval.multistep_total;
			double accuracy = total > 0 ? (double)correct / (double)total : 0.0;
			if (config->best_model_path != NULL && total > 0 && accuracy > best_eval_accuracy)
			{
				char best_error[256] = "";
				if (transformer_model_save(
						model,
						config->best_model_path,
						resolved_activation,
						epoch_beta,
						best_error,
						sizeof(best_error)
					) != 0)
				{
					fprintf(stderr, "保存最佳权重失败：%s\n", best_error);
					exit_code = 1;
					break;
				}
				best_eval_accuracy = accuracy;
				printf("新的留出最佳：%d/%d = %.2f%%，已保存到 %s\n",
					correct, total, 100.0 * accuracy, config->best_model_path);
				fflush(stdout);
			}
			printf(
				"epoch %2d/%d | loss %.4f | lr %.6g | beta %.4g | 低梯度单元 %.1f%% | %.1fs | 测试 %d/%d (%.2f%%) +:%d/%d -:%d/%d *:%d/%d 多步:%d/%d (3数:%d/%d 4数:%d/%d 5数:%d/%d)\n",
				epoch,
				config->epochs,
				loss_value,
				epoch_learning_rate,
				(double)epoch_beta,
				inactive_percent,
				elapsed,
				correct,
				total,
				total > 0 ? 100.0 * (double)correct / (double)total : 0.0,
				last_eval.plus_correct,
				last_eval.plus_total,
				last_eval.minus_correct,
				last_eval.minus_total,
				last_eval.mul_correct,
				last_eval.mul_total,
				last_eval.multistep_correct,
				last_eval.multistep_total,
				last_eval.multi_correct_by_operands[3],
				last_eval.multi_total_by_operands[3],
				last_eval.multi_correct_by_operands[4],
				last_eval.multi_total_by_operands[4],
				last_eval.multi_correct_by_operands[5],
				last_eval.multi_total_by_operands[5]
			);
			fflush(stdout);
		}
		else
		{
			printf(
				"epoch %2d/%d | loss %.4f | lr %.6g | beta %.4g | 低梯度单元 %.1f%% | %.1fs\n",
				epoch,
				config->epochs,
				loss_value,
				epoch_learning_rate,
				(double)epoch_beta,
				inactive_percent,
				elapsed
			);
			fflush(stdout);
		}

		if (log_file != NULL)
		{
			fprintf(
				log_file,
				"%d,%.6f,%.8g,%.6g,%.3f,%.3f",
				epoch,
				loss_value,
				epoch_learning_rate,
				(double)epoch_beta,
				elapsed,
				inactive_percent
			);
			if (should_evaluate)
			{
				fprintf(
					log_file,
					",%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
					last_eval.plus_correct + last_eval.minus_correct
						+ last_eval.mul_correct + last_eval.multistep_correct,
					last_eval.plus_total + last_eval.minus_total
						+ last_eval.mul_total + last_eval.multistep_total,
					last_eval.plus_correct,
					last_eval.plus_total,
					last_eval.minus_correct,
					last_eval.minus_total,
					last_eval.mul_correct,
					last_eval.mul_total,
					last_eval.multistep_correct,
					last_eval.multistep_total
				);
			}
			else
			{
				fprintf(log_file, ",,,,,,,,,,\n");
			}
			fflush(log_file);
		}
	}

	if (exit_code == 0)
	{
		char save_error[256] = "";
		if (transformer_model_save(
				model,
				config->model_path,
				resolved_activation,
				last_beta,
				save_error,
				sizeof(save_error)
			) != 0)
		{
			fprintf(stderr, "保存模型失败：%s\n", save_error);
			exit_code = 1;
		}
		else
		{
			int correct = last_eval.plus_correct + last_eval.minus_correct
				+ last_eval.mul_correct + last_eval.multistep_correct;
			int total = last_eval.plus_total + last_eval.minus_total
				+ last_eval.mul_total + last_eval.multistep_total;
			printf(
				"\n训练完成，模型已保存到 %s\n测试集（第 %d 轮，共 %d 题）：整题正确 %d 题，%.2f%%\n"
				"两数 +:%d/%d  -:%d/%d  *:%d/%d；多步（3~5 数）:%d/%d\n",
				config->model_path,
				last_eval_epoch,
				total,
				correct,
				total > 0 ? 100.0 * (double)correct / (double)total : 0.0,
				last_eval.plus_correct,
				last_eval.plus_total,
				last_eval.minus_correct,
				last_eval.minus_total,
				last_eval.mul_correct,
				last_eval.mul_total,
				last_eval.multistep_correct,
				last_eval.multistep_total
			);
			if (config->log_path != NULL)
			{
				printf("训练日志：%s\n", config->log_path);
			}
		}
	}

	if (log_file != NULL)
	{
		fclose(log_file);
	}
	free(model);
	free(gradient_sum);
	free(adam_m);
	free(adam_v);
	free(thread_gradients);
	free(scratches);
	free(thread_losses);
	free(shuffled);
	dataset_free(&dataset);
	return exit_code;
}
