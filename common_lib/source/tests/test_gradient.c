#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "trainer.h"

// 把结构体中某个参数的地址换算为连续参数数组的下标
static int parameter_index(const void* address, const transformer_model_t* model)
{
	return (int)((const float*)address - (const float*)model);
}

int main(void)
{
	transformer_model_t* model = calloc(1, sizeof(transformer_model_t));
	transformer_model_t* gradient = calloc(1, sizeof(transformer_model_t));
	transformer_model_t* scratch_gradient = calloc(1, sizeof(transformer_model_t));
	trainer_scratch_t* scratch = trainer_scratch_create();
	if (model == NULL || gradient == NULL || scratch_gradient == NULL || scratch == NULL)
	{
		fprintf(stderr, "梯度检查无法分配内存。\n");
		return 1;
	}

	token_t tokens[TRANSFORMER_MAX_SEQ_LEN];
	size_t token_count = 0;
	const char* text = "# 99 * 99 = @ 99 * 99 = 9801 $ 9801 !";
	if (tokenizer_encode_text(text, tokens, TRANSFORMER_MAX_SEQ_LEN, &token_count) != TOKENIZER_SUCCESS)
	{
		fprintf(stderr, "梯度检查的样例编码失败。\n");
		return 1;
	}

	transformer_model_init_random(model, 12345u);
	/*
	 * 正式初始化把两条残差分支的输出投影清零，此时通向注意力和第一层
	 * 前馈网络的梯度天然为 0。梯度检查先给它们一个小的非零值，才能真正
	 * 检查这些路径的反向公式。
	 */
	for (size_t l = 0; l < TRANSFORMER_N_LAYERS; l++)
	{
		for (size_t o = 0; o < TRANSFORMER_D_MODEL; o++)
		{
			for (size_t i = 0; i < TRANSFORMER_D_MODEL; i++)
			{
				model->layer[l].w_o[o][i] = 0.01f * sinf((float)(l * 4096 + o * 64 + i + 1));
			}
			for (size_t f = 0; f < TRANSFORMER_D_FF; f++)
			{
				model->layer[l].w_fc2[o][f] = 0.01f * sinf((float)(l * 8192 + o * 128 + f + 7));
			}
		}
	}
	size_t think_pos = 0;
	while (tokens[think_pos] != TOKEN_THINK_OPEN)
	{
		think_pos++;
	}
	int supervised_tokens = (int)(token_count - think_pos - 1);
	printf("单样本有 %d 个被监督 token，下面分别检查 ReLU 与 Softplus 两种激活的反向梯度。\n",
		supervised_tokens);

	const float* flat = (const float*)model;
	float* flat_gradient = (float*)gradient;
	int indices[] = {
		parameter_index(&model->token_embedding[15][3], model),
		parameter_index(&model->position_embedding[10][7], model),
		parameter_index(&model->layer[0].w_qkv[5][1], model),
		parameter_index(&model->layer[0].b_qkv[10], model),
		parameter_index(&model->layer[0].w_o[2][3], model),
		parameter_index(&model->layer[0].ln1_gamma[4], model),
		parameter_index(&model->layer[0].ln2_beta[6], model),
		parameter_index(&model->layer[0].w_fc1[7][9], model),
		parameter_index(&model->layer[0].w_fc2[3][20], model),
		parameter_index(&model->layer[0].b_fc1[2], model),
		parameter_index(&model->layer[1].w_qkv[70][10], model),
		parameter_index(&model->layer[1].b_qkv[60], model),
		parameter_index(&model->layer[1].w_o[5][6], model),
		parameter_index(&model->layer[1].w_fc1[50][15], model),
		parameter_index(&model->layer[1].w_fc2[8][100], model),
		parameter_index(&model->final_ln_gamma[5], model),
		parameter_index(&model->final_ln_beta[8], model),
	};
	int index_count = (int)(sizeof(indices) / sizeof(indices[0]));
	int failed = 0;
	float check_betas[] = {0.0f, 2.5f};
	const char* check_names[] = {"ReLU", "Softplus(beta=2.5)"};

	for (int activation_case = 0; activation_case < 2; activation_case++)
	{
		float check_beta = check_betas[activation_case];
		memset(gradient, 0, sizeof(*gradient));
		float loss = trainer_loss_and_grad(
			model,
			tokens,
			token_count,
			scratch,
			check_beta,
			1.0f,
			gradient
		);
		printf("--- %s | 单样本损失之和 %.6f ---\n", check_names[activation_case], loss);

		// 用中心差分数值近似偏导数，与解析反向传播结果逐项比较
		for (int i = 0; i < index_count; i++)
		{
			int index = indices[i];
			float* parameter = (float*)flat + index;
			float original = *parameter;
			// float 累加整个样本约 47 的损失时有舍入误差；稍大的步长能压低差分噪声
			float epsilon = 1.0e-2f;

			*parameter = original + epsilon;
			memset(scratch_gradient, 0, sizeof(*scratch_gradient));
			float positive = trainer_loss_and_grad(
				model, tokens, token_count, scratch, check_beta, 0.0f, scratch_gradient
			);
			*parameter = original - epsilon;
			memset(scratch_gradient, 0, sizeof(*scratch_gradient));
			float negative = trainer_loss_and_grad(
				model, tokens, token_count, scratch, check_beta, 0.0f, scratch_gradient
			);
			*parameter = original;

			float numerical = (positive - negative) / (2.0f * epsilon);
			float analytical = flat_gradient[index];
			float absolute_error = fabsf(numerical - analytical);
			float tolerance = 5.0e-3f + 2.0e-2f * fabsf(analytical);
			int ok = absolute_error <= tolerance;
			printf("参数 %6d | 解析 %+.6f | 数值 %+.6f | 误差 %.2e %s\n",
				index, (double)analytical, (double)numerical, (double)absolute_error, ok ? "通过" : "失败");
			if (!ok)
			{
				failed++;
			}
		}
	}

	free(scratch_gradient);
	trainer_scratch_destroy(scratch);
	free(gradient);
	free(model);
	if (failed == 0)
	{
		printf("梯度检查通过：ReLU 与 Softplus 各 %d 个参数均匹配。\n", index_count);
		return 0;
	}
	fprintf(stderr, "梯度检查失败：%d 项超出容差。\n", failed);
	return 1;
}
