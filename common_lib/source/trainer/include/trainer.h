#ifndef TRAINER_H
#define TRAINER_H

#include <stddef.h>
#include <stdint.h>
#include "transformer.h"

/*
 * 训练器采用“逐样本前向/反向 + 线程内累加梯度，再跨线程求和”的方式。
 * 与一次性展开整个 batch 的 Transformer 实现等价，但内存只用一份样本的激活，
 * 更适合这个纯 C、方便阅读的教学项目。
 */

typedef struct
{
	const char* dataset_path;
	const char* model_path;
	const char* log_path;
	const char* best_model_path;	// 可选：评测整题正确率创新高时另存一份权重
	const char* init_model_path;	// 非空时从该权重继续训练；空则从头随机初始化
	int activation;				// -1 自动（续训继承权重，否则 ReLU）；0 ReLU；1 Softplus
	float softplus_beta_start;	// Softplus 起始 beta；<0 时续训继承权重，否则默认 1
	float softplus_beta_end;	// Softplus 最终 beta，按训练步数几何退火
	int epochs;
	int batch_size;
	float learning_rate;
	float weight_decay;
	int holdout_modulus;
	int eval_every;
	int threads;
	uint32_t seed;
}
train_config_t;

// 填入默认训练参数（覆盖两数与 3~5 数多步算式的批量训练、AdamW、稳定留出）
void trainer_config_default(train_config_t* config);

// 执行完整训练并写出模型和 CSV 日志；成功返回 0，失败返回 1
int trainer_run(const train_config_t* config);

// 供梯度检查程序使用的临时工作区；每个线程使用独立的一份
typedef struct trainer_scratch trainer_scratch_t;
trainer_scratch_t* trainer_scratch_create(void);
void trainer_scratch_destroy(trainer_scratch_t* scratch);

/*
 * 对一条完整序列做前向和反向传播。
 * - 损失只统计 @ 之后的答案 token（包括结束符 !）。
 * - 返回该样本所有被监督 token 的交叉熵之和（未除以 token 数）。
 * - gradient 会累加 grad_scale 倍梯度，函数本身不清空它。
 * - softplus_beta<=0 使用 ReLU；大于 0 使用 ln(1+exp(beta*x))/beta。
 * - 主训练器令 grad_scale = 1 / 整个 batch 的监督 token 数，使梯度与
 *   “对 batch 中所有监督 token 求平均交叉熵”完全一致。
 */
float trainer_loss_and_grad(
	const transformer_model_t* model,
	const token_t* tokens,
	size_t n_tokens,
	trainer_scratch_t* scratch,
	float softplus_beta,
	float grad_scale,
	transformer_model_t* gradient
);

#endif
