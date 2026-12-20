#include <math.h>
#include <stdio.h>
#include <string.h>
#include "transformer.h"

// 文件头固定为 32 字节，保存结构尺寸、激活方式与最终 beta
#define TRANSFORMER_CHECKPOINT_MAGIC 0x31524654u
#define TRANSFORMER_CHECKPOINT_VERSION 2u

typedef struct
{
	uint32_t magic;
	uint16_t version;
	uint16_t header_size;
	uint16_t vocab_size;
	uint16_t max_seq_len;
	uint16_t d_model;
	uint16_t n_heads;
	uint16_t n_layers;
	uint16_t d_ff;
	uint32_t n_parameters;
	uint32_t activation;
	float softplus_beta;
}
transformer_checkpoint_header_t;

_Static_assert(sizeof(float) == 4, "模型文件格式假定 float 占 4 字节");
_Static_assert(sizeof(transformer_checkpoint_header_t) == 32, "模型文件头应为 32 字节");
_Static_assert(
	sizeof(transformer_model_t) == (size_t)TRANSFORMER_PARAMETER_COUNT * sizeof(float),
	"模型结构体必须由连续的 float 参数组成"
);

// xorshift32：实现简单、与平台无关，足以用于初始化与数据打乱
static uint32_t random_next(uint32_t* state)
{
	uint32_t x = *state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

// 均匀分布 (0, 1)，避开 log(0)
static float random_uniform(uint32_t* state)
{
	uint32_t value = random_next(state) >> 8;
	return ((float)value + 1.0f) / 16777217.0f;
}

// Box-Muller 变换，把两个均匀随机数变成一个标准正态随机数
static float random_normal(uint32_t* state)
{
	float u1 = random_uniform(state);
	float u2 = random_uniform(state);
	return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

// 前向 LayerNorm 同时保存归一化结果和标准差的倒数，反向传播会使用
static void layer_norm_forward(
	const float* x,
	size_t token_count,
	const float* gamma,
	const float* beta,
	float* out,
	float* xhat,
	float* rstd
)
{
	for (size_t t = 0; t < token_count; t++)
	{
		const float* row = x + t * TRANSFORMER_D_MODEL;
		float* normalized = xhat + t * TRANSFORMER_D_MODEL;
		float* output = out + t * TRANSFORMER_D_MODEL;
		float mean = 0.0f;
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			mean += row[d];
		}
		mean /= (float)TRANSFORMER_D_MODEL;

		float variance = 0.0f;
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			float delta = row[d] - mean;
			variance += delta * delta;
		}
		variance /= (float)TRANSFORMER_D_MODEL;
		rstd[t] = 1.0f / sqrtf(variance + TRANSFORMER_LN_EPSILON);

		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			normalized[d] = (row[d] - mean) * rstd[t];
			// 可学习的 gamma/beta 让模型自行决定每一维的缩放和偏移
			output[d] = normalized[d] * gamma[d] + beta[d];
		}
	}
}

// 归一化向量的点积，注意力打分和输出投影都会用到
static float dot_product(const float* a, const float* b, size_t length)
{
	float sum = 0.0f;
	for (size_t i = 0; i < length; i++)
	{
		sum += a[i] * b[i];
	}
	return sum;
}

// 初始化一个全连接层的权重；bias 用与 PyTorch 线性层类似的均匀分布
static void initialize_linear(
	uint32_t* rng,
	float* weight,
	float* bias,
	size_t out_dim,
	size_t in_dim,
	float initial_weight_scale
)
{
	for (size_t o = 0; o < out_dim; o++)
	{
		for (size_t i = 0; i < in_dim; i++)
		{
			weight[o * in_dim + i] = random_normal(rng) * initial_weight_scale;
		}
	}
	float bound = 1.0f / sqrtf((float)in_dim);
	for (size_t o = 0; o < out_dim; o++)
	{
		bias[o] = (2.0f * random_uniform(rng) - 1.0f) * bound;
	}
}

// 按 GPT 常见做法初始化：小方差权重，并把两条残差分支的输出投影清零
void transformer_model_init_random(transformer_model_t* model, uint32_t seed)
{
	memset(model, 0, sizeof(*model));
	uint32_t rng = seed == 0 ? 0x12345678u : seed;
	const float scale = 0.02f;

	for (size_t t = 0; t < TRANSFORMER_VOCAB_SIZE; t++)
	{
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			model->token_embedding[t][d] = random_normal(&rng) * scale;
		}
	}
	for (size_t position = 0; position < TRANSFORMER_MAX_SEQ_LEN; position++)
	{
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			model->position_embedding[position][d] = random_normal(&rng) * scale;
		}
	}

	for (size_t l = 0; l < TRANSFORMER_N_LAYERS; l++)
	{
		transformer_layer_t* layer = &model->layer[l];
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			layer->ln1_gamma[d] = 1.0f;
			layer->ln1_beta[d] = 0.0f;
			layer->ln2_gamma[d] = 1.0f;
			layer->ln2_beta[d] = 0.0f;
		}

		initialize_linear(
			&rng,
			&layer->w_qkv[0][0],
			layer->b_qkv,
			3 * TRANSFORMER_D_MODEL,
			TRANSFORMER_D_MODEL,
			scale
		);
		initialize_linear(
			&rng,
			&layer->w_o[0][0],
			layer->b_o,
			TRANSFORMER_D_MODEL,
			TRANSFORMER_D_MODEL,
			scale
		);
		initialize_linear(
			&rng,
			&layer->w_fc1[0][0],
			layer->b_fc1,
			TRANSFORMER_D_FF,
			TRANSFORMER_D_MODEL,
			scale
		);
		initialize_linear(
			&rng,
			&layer->w_fc2[0][0],
			layer->b_fc2,
			TRANSFORMER_D_MODEL,
			TRANSFORMER_D_FF,
			scale
		);
		// 零初始化投影，训练刚开始时每层近似于恒等映射，梯度更稳定
		memset(layer->w_o, 0, sizeof(layer->w_o));
		memset(layer->w_fc2, 0, sizeof(layer->w_fc2));
	}

	for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
	{
		model->final_ln_gamma[d] = 1.0f;
		model->final_ln_beta[d] = 0.0f;
	}
}

// 前馈网络激活：Softplus(beta) 随 beta 增大逐渐逼近 ReLU；beta<=0 直接使用 ReLU
static float activate(float value, float softplus_beta)
{
	if (softplus_beta <= 0.0f)
	{
		return value > 0.0f ? value : 0.0f;
	}
	float z = softplus_beta * value;
	return (fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)))) / softplus_beta;
}

// 多头因果自注意力：位置 t 只能看见 0..t，不能偷看后面的答案
static void attention_forward(
	size_t layer_index,
	size_t token_count,
	transformer_cache_t* cache
)
{
	const float scale = 1.0f / sqrtf((float)TRANSFORMER_HEAD_DIM);

	for (size_t head = 0; head < TRANSFORMER_N_HEADS; head++)
	{
		size_t head_offset = head * TRANSFORMER_HEAD_DIM;
		for (size_t i = 0; i < token_count; i++)
		{
			float scores[TRANSFORMER_MAX_SEQ_LEN];
			float* probs = cache->attention_probs[layer_index][head][i];
			float maximum = -3.402823466e38f;

			// 第一步：当前查询与所有可见键做点积
			for (size_t j = 0; j <= i; j++)
			{
				float score = dot_product(
					&cache->query[layer_index][i][head_offset],
					&cache->key[layer_index][j][head_offset],
					TRANSFORMER_HEAD_DIM
				) * scale;
				scores[j] = score;
				if (score > maximum)
				{
					maximum = score;
				}
				probs[j] = 0.0f;
			}

			// 第二步：数值稳定的 softmax，让可见位置的权重之和为 1
			float denominator = 0.0f;
			for (size_t j = 0; j <= i; j++)
			{
				probs[j] = expf(scores[j] - maximum);
				denominator += probs[j];
			}
			for (size_t j = 0; j <= i; j++)
			{
				probs[j] /= denominator;
			}
			// 未来位置保留 0，既直观也方便反向传播
			for (size_t j = i + 1; j < token_count; j++)
			{
				probs[j] = 0.0f;
			}

			// 第三步：用注意力权重对值向量加权求和
			for (size_t d = 0; d < TRANSFORMER_HEAD_DIM; d++)
			{
				float sum = 0.0f;
				for (size_t j = 0; j <= i; j++)
				{
					sum += probs[j] * cache->value[layer_index][j][head_offset + d];
				}
				cache->attention_concat[layer_index][i][head_offset + d] = sum;
			}
		}
	}
}

// 计算一个 transformer 层的全部前向步骤
static void block_forward(
	const transformer_model_t* model,
	size_t layer_index,
	const float* input,
	size_t token_count,
	transformer_cache_t* cache,
	float softplus_beta
)
{
	const transformer_layer_t* layer = &model->layer[layer_index];
	layer_norm_forward(
		input,
		token_count,
		layer->ln1_gamma,
		layer->ln1_beta,
		&cache->ln1_out[layer_index][0][0],
		&cache->ln1_xhat[layer_index][0][0],
		cache->ln1_rstd[layer_index]
	);

	// 一个矩阵同时算出 Q、K、V；结果拆到三个独立缓冲区中供各个头使用
	for (size_t t = 0; t < token_count; t++)
	{
		const float* x = &cache->ln1_out[layer_index][t][0];
		for (size_t o = 0; o < 3 * TRANSFORMER_D_MODEL; o++)
		{
			float value = layer->b_qkv[o];
			for (size_t i = 0; i < TRANSFORMER_D_MODEL; i++)
			{
				value += layer->w_qkv[o][i] * x[i];
			}
			if (o < TRANSFORMER_D_MODEL)
			{
				cache->query[layer_index][t][o] = value;
			}
			else if (o < 2 * TRANSFORMER_D_MODEL)
			{
				cache->key[layer_index][t][o - TRANSFORMER_D_MODEL] = value;
			}
			else
			{
				cache->value[layer_index][t][o - 2 * TRANSFORMER_D_MODEL] = value;
			}
		}
	}

	attention_forward(layer_index, token_count, cache);

	// 多头拼接经过输出投影，然后加上残差连接
	for (size_t t = 0; t < token_count; t++)
	{
		const float* concatenated = &cache->attention_concat[layer_index][t][0];
		for (size_t o = 0; o < TRANSFORMER_D_MODEL; o++)
		{
			float value = layer->b_o[o];
			for (size_t i = 0; i < TRANSFORMER_D_MODEL; i++)
			{
				value += layer->w_o[o][i] * concatenated[i];
			}
			cache->x_mid[layer_index][t][o] = input[t * TRANSFORMER_D_MODEL + o] + value;
		}
	}

	layer_norm_forward(
		&cache->x_mid[layer_index][0][0],
		token_count,
		layer->ln2_gamma,
		layer->ln2_beta,
		&cache->ln2_out[layer_index][0][0],
		&cache->ln2_xhat[layer_index][0][0],
		cache->ln2_rstd[layer_index]
	);

	// 逐位置前馈网络：D -> D_FF（ReLU 或 beta-Softplus）-> D
	for (size_t t = 0; t < token_count; t++)
	{
		const float* x = &cache->ln2_out[layer_index][t][0];
		for (size_t f = 0; f < TRANSFORMER_D_FF; f++)
		{
			float value = layer->b_fc1[f];
			for (size_t i = 0; i < TRANSFORMER_D_MODEL; i++)
			{
				value += layer->w_fc1[f][i] * x[i];
			}
			cache->fc1_pre[layer_index][t][f] = value;
			cache->fc1_act[layer_index][t][f] = activate(value, softplus_beta);
		}

		const float* hidden = &cache->fc1_act[layer_index][t][0];
		for (size_t o = 0; o < TRANSFORMER_D_MODEL; o++)
		{
			float value = layer->b_fc2[o];
			for (size_t f = 0; f < TRANSFORMER_D_FF; f++)
			{
				value += layer->w_fc2[o][f] * hidden[f];
			}
			cache->x_out[layer_index][t][o] = cache->x_mid[layer_index][t][o] + value;
		}
	}
}

// 前向主函数：嵌入 -> 若干层 -> 最终层归一化 -> 与词嵌入共享权重的输出投影
void transformer_forward(
	const transformer_model_t* model,
	const token_t* tokens,
	size_t n_tokens,
	transformer_cache_t* cache,
	float softplus_beta
)
{
	if (n_tokens > TRANSFORMER_MAX_SEQ_LEN)
	{
		n_tokens = TRANSFORMER_MAX_SEQ_LEN;
	}

	const float* layer_input = NULL;
	for (size_t t = 0; t < n_tokens; t++)
	{
		// 同一个词在不同位置有不同含义，所以加上可学习的位置嵌入
		token_t token = tokens[t] < TRANSFORMER_VOCAB_SIZE ? tokens[t] : 0;
		for (size_t d = 0; d < TRANSFORMER_D_MODEL; d++)
		{
			cache->final_ln_xhat[t][d] = model->token_embedding[token][d] + model->position_embedding[t][d];
		}
	}

	// 第 0 层输入暂存在 final_ln_xhat 的前缀里，随后每层都读取上一层的 x_out
	layer_input = &cache->final_ln_xhat[0][0];
	for (size_t l = 0; l < TRANSFORMER_N_LAYERS; l++)
	{
		block_forward(model, l, layer_input, n_tokens, cache, softplus_beta);
		layer_input = &cache->x_out[l][0][0];
	}

	// 循环结束时 layer_input 指向最后一层的输出
	layer_norm_forward(
		layer_input,
		n_tokens,
		model->final_ln_gamma,
		model->final_ln_beta,
		&cache->final_ln_out[0][0],
		&cache->final_ln_xhat[0][0],
		cache->final_ln_rstd
	);

	// 输出投影不另设权重，直接复用 token_embedding：logits[t][v] = h_t · E_v
	for (size_t t = 0; t < n_tokens; t++)
	{
		const float* hidden = &cache->final_ln_out[t][0];
		for (size_t v = 0; v < TRANSFORMER_VOCAB_SIZE; v++)
		{
			cache->logits[t][v] = dot_product(hidden, model->token_embedding[v], TRANSFORMER_D_MODEL);
		}
	}
}

// 统一处理文件错误，避免调用者拿到空错误信息
static void set_error(char* error, size_t capacity, const char* message)
{
	if (error != NULL && capacity > 0)
	{
		snprintf(error, capacity, "%s", message);
	}
}

// 保存模型：先是固定头，再是连续排列的 float 参数
int transformer_model_save(
	const transformer_model_t* model,
	const char* path,
	int activation,
	float softplus_beta,
	char* error,
	size_t error_capacity
)
{
	if (model == NULL || path == NULL)
	{
		set_error(error, error_capacity, "保存模型时收到空指针");
		return -1;
	}

	FILE* file = fopen(path, "wb");
	if (file == NULL)
	{
		set_error(error, error_capacity, "无法打开模型文件进行写入");
		return -1;
	}

	transformer_checkpoint_header_t header;
	memset(&header, 0, sizeof(header));
	header.magic = TRANSFORMER_CHECKPOINT_MAGIC;
	header.version = TRANSFORMER_CHECKPOINT_VERSION;
	header.header_size = (uint16_t)sizeof(header);
	header.vocab_size = (uint16_t)TRANSFORMER_VOCAB_SIZE;
	header.max_seq_len = (uint16_t)TRANSFORMER_MAX_SEQ_LEN;
	header.d_model = (uint16_t)TRANSFORMER_D_MODEL;
	header.n_heads = (uint16_t)TRANSFORMER_N_HEADS;
	header.n_layers = (uint16_t)TRANSFORMER_N_LAYERS;
	header.d_ff = (uint16_t)TRANSFORMER_D_FF;
	header.n_parameters = (uint32_t)TRANSFORMER_PARAMETER_COUNT;
	header.activation = activation == TRANSFORMER_ACTIVATION_SOFTPLUS ? 1u : 0u;
	header.softplus_beta = header.activation ? softplus_beta : 0.0f;

	int failed = fwrite(&header, sizeof(header), 1, file) != 1;
	if (!failed)
	{
		failed = fwrite(model, sizeof(float), (size_t)TRANSFORMER_PARAMETER_COUNT, file)
			!= (size_t)TRANSFORMER_PARAMETER_COUNT;
	}
	if (fclose(file) != 0)
	{
		failed = 1;
	}
	if (failed)
	{
		set_error(error, error_capacity, "写入模型文件失败");
		return -1;
	}
	return 0;
}

// 读取模型并校验词表、序列长度、维度等是否与当前编译的模型完全一致
int transformer_model_load(
	transformer_model_t* model,
	const char* path,
	int* activation_out,
	float* softplus_beta_out,
	char* error,
	size_t error_capacity
)
{
	if (model == NULL || path == NULL)
	{
		set_error(error, error_capacity, "读取模型时收到空指针");
		return -1;
	}

	FILE* file = fopen(path, "rb");
	if (file == NULL)
	{
		snprintf(error, error_capacity, "无法打开模型文件：%s", path);
		return -1;
	}

	transformer_checkpoint_header_t header;
	size_t header_read = fread(&header, sizeof(header), 1, file);
	if (header_read != 1 || header.magic != TRANSFORMER_CHECKPOINT_MAGIC
		|| header.version != TRANSFORMER_CHECKPOINT_VERSION
		|| header.header_size != sizeof(header)
		|| header.vocab_size != TRANSFORMER_VOCAB_SIZE
		|| header.max_seq_len != TRANSFORMER_MAX_SEQ_LEN
		|| header.d_model != TRANSFORMER_D_MODEL
		|| header.n_heads != TRANSFORMER_N_HEADS
		|| header.n_layers != TRANSFORMER_N_LAYERS
		|| header.d_ff != TRANSFORMER_D_FF
		|| header.n_parameters != (uint32_t)TRANSFORMER_PARAMETER_COUNT
		|| (header.activation != 0u && header.activation != 1u)
		|| !isfinite(header.softplus_beta) || header.softplus_beta < 0.0f)
	{
		fclose(file);
		set_error(error, error_capacity, "模型文件头不匹配：请确认模型由同一份 C 代码训练");
		return -1;
	}

	size_t parameters_read = fread(model, sizeof(float), (size_t)TRANSFORMER_PARAMETER_COUNT, file);
	fclose(file);
	if (parameters_read != (size_t)TRANSFORMER_PARAMETER_COUNT)
	{
		set_error(error, error_capacity, "模型文件不完整，参数数量不足");
		return -1;
	}
	if (activation_out != NULL)
	{
		*activation_out = header.activation == 1u
			? TRANSFORMER_ACTIVATION_SOFTPLUS
			: TRANSFORMER_ACTIVATION_RELU;
	}
	if (softplus_beta_out != NULL)
	{
		*softplus_beta_out = header.activation == 1u ? header.softplus_beta : 0.0f;
	}
	return 0;
}
