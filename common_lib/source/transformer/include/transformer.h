#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <stddef.h>
#include <stdint.h>
#include "tokenizer.h"

/*
 * 一个很小的、仅含解码器的 Transformer（decoder-only）。
 * 与 GPT 一样，它根据前文逐个预测下一个 token：
 *
 *   token 嵌入 + 位置嵌入
 *     -> N 层 [层归一化 -> 因果自注意力 -> 残差 -> 层归一化 -> 前馈网络 -> 残差]
 *     -> 最终层归一化 -> 与输入嵌入共享权重的输出投影
 *
 * 所有矩阵都采用“行是输出维、列是输入维”的布局，前向计算就是
 *   y[o] = b[o] + sum_i W[o][i] * x[i]
 * 训练端和预测端共用此文件，保证两边的结构完全一致。
 */

// 词表的大小（可出现的不同 token 数），直接继承分词器的字符表；当前为 18。
#define TRANSFORMER_VOCAB_SIZE TOKENIZER_VOCAB_SIZE

// 这些常量可用编译器 -D 选项覆盖，以构建不同规模的对照模型；默认即提交的模型。
// 最大序列长度（以 token 计），包含 BOS/EOS、提示词和模型续写。
// 它同时决定位置嵌入表、缓存数组和模型文件头记录的序列上限；当前为 128。
#ifndef TRANSFORMER_MAX_SEQ_LEN
#define TRANSFORMER_MAX_SEQ_LEN 128
#endif
// 每个 token 的隐藏向量宽度，也是残差路径、注意力和 LayerNorm 的通道数。
// 当前为 128；必须能被 TRANSFORMER_N_HEADS 整除。
#ifndef TRANSFORMER_D_MODEL
#define TRANSFORMER_D_MODEL 128
#endif
// 每层多头注意力的头数。每个头在 D_MODEL 宽度内独立计算注意力，
// 再把各个头拼回原来的宽度；当前为 8。
#ifndef TRANSFORMER_N_HEADS
#define TRANSFORMER_N_HEADS 8
#endif
// Transformer 解码块的堆叠层数；每层都有独立的可训练参数。当前为 5。
#ifndef TRANSFORMER_N_LAYERS
#define TRANSFORMER_N_LAYERS 5
#endif
// 前馈网络（FFN）中间层的宽度：D_MODEL → D_FF → D_MODEL。当前为 512。
#ifndef TRANSFORMER_D_FF
#define TRANSFORMER_D_FF 512
#endif
// 每个注意力头的向量维度，由 D_MODEL 均分给 N_HEADS 得到；当前 128 / 8 = 16。
// 它也是 Q/K/V 的分块步长，以及注意力打分缩放 sqrt(HEAD_DIM) 中使用的维度。
#define TRANSFORMER_HEAD_DIM (TRANSFORMER_D_MODEL / TRANSFORMER_N_HEADS)

// LayerNorm 分母中的稳定项：sqrt(方差 + epsilon)，避免方差为 0 时除以零。
// 当前为 1e-5；它是固定的数值常数，不是学习率或 Dropout 概率。
#define TRANSFORMER_LN_EPSILON 1.0e-5f

// 前馈网络的激活方式。模型权重文件会记录激活类型与最终 Softplus beta。
typedef enum
{
	TRANSFORMER_ACTIVATION_RELU     = 0,
	TRANSFORMER_ACTIVATION_SOFTPLUS = 1,
}
transformer_activation_t;

// 单层可训练参数：两个层归一化、注意力投影、前馈网络
typedef struct
{
	float ln1_gamma[TRANSFORMER_D_MODEL];
	float ln1_beta[TRANSFORMER_D_MODEL];
	float w_qkv[3 * TRANSFORMER_D_MODEL][TRANSFORMER_D_MODEL];
	float b_qkv[3 * TRANSFORMER_D_MODEL];
	float w_o[TRANSFORMER_D_MODEL][TRANSFORMER_D_MODEL];
	float b_o[TRANSFORMER_D_MODEL];
	float ln2_gamma[TRANSFORMER_D_MODEL];
	float ln2_beta[TRANSFORMER_D_MODEL];
	float w_fc1[TRANSFORMER_D_FF][TRANSFORMER_D_MODEL];
	float b_fc1[TRANSFORMER_D_FF];
	float w_fc2[TRANSFORMER_D_MODEL][TRANSFORMER_D_FF];
	float b_fc2[TRANSFORMER_D_MODEL];
}
transformer_layer_t;

// 完整模型。所有成员都是 float，因此可以当作一个连续参数数组保存或交给 Adam
typedef struct
{
	float token_embedding[TRANSFORMER_VOCAB_SIZE][TRANSFORMER_D_MODEL];
	float position_embedding[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	transformer_layer_t layer[TRANSFORMER_N_LAYERS];
	float final_ln_gamma[TRANSFORMER_D_MODEL];
	float final_ln_beta[TRANSFORMER_D_MODEL];
}
transformer_model_t;

// 前向传播时保存的中间结果，反向传播和预测端都会用到
typedef struct
{
	float ln1_out[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float ln1_xhat[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float ln1_rstd[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN];
	float query[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float key[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float value[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float attention_probs[TRANSFORMER_N_LAYERS][TRANSFORMER_N_HEADS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_MAX_SEQ_LEN];
	float attention_concat[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float x_mid[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float ln2_out[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float ln2_xhat[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float ln2_rstd[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN];
	float fc1_pre[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_FF];
	float fc1_act[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_FF];
	float x_out[TRANSFORMER_N_LAYERS][TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float final_ln_xhat[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float final_ln_rstd[TRANSFORMER_MAX_SEQ_LEN];
	float final_ln_out[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_D_MODEL];
	float logits[TRANSFORMER_MAX_SEQ_LEN][TRANSFORMER_VOCAB_SIZE];
}
transformer_cache_t;

// 参数总数；模型结构体只由 float 数组组成，sizeof 可以直接换算
enum
{
	TRANSFORMER_PARAMETER_COUNT = (int)(sizeof(transformer_model_t) / sizeof(float)),
};

// 使用给定种子按正态分布初始化，便于复现实验
void transformer_model_init_random(transformer_model_t* model, uint32_t seed);

/*
 * 完整前向传播：tokens 有 n_tokens 个（不超过 TRANSFORMER_MAX_SEQ_LEN）。
 * 结果写入 cache->logits[t][v]，表示第 t 个位置之后出现词元 v 的未归一化分数。
 * softplus_beta <= 0 使用 ReLU；大于 0 使用 ln(1 + exp(beta*x))/beta。
 */
void transformer_forward(
	const transformer_model_t* model,
	const token_t* tokens,
	size_t n_tokens,
	transformer_cache_t* cache,
	float softplus_beta
);

/*
 * 二进制模型文件读写。成功返回 0，失败返回 -1 并把原因写入 error。
 * 文件头会记录激活类型与最终 beta（ReLU 时保存为 0），预测端据此还原激活。
 */
int transformer_model_save(
	const transformer_model_t* model,
	const char* path,
	int activation,
	float softplus_beta,
	char* error,
	size_t error_capacity
);

int transformer_model_load(
	transformer_model_t* model,
	const char* path,
	int* activation_out,
	float* softplus_beta_out,
	char* error,
	size_t error_capacity
);

#endif
