# 可选的辅助脚本（Python）

**构建、训练、模型加载和交互预测都不需要 Python。** 这里的脚本只用于扩充多步训练数据、参数对照、独立复核和画图；它们归训练应用管理，统一由 `apps/training/Makefile` 调用。

| 脚本 | 作用 | 是否需要第三方包 |
| --- | --- | --- |
| `generate_dataset.py` | 按“乘法优先、同级从左到右、逐级化简”的规则校验原数据，并生成多步算式的推理链；可写出 `expanded_dataset.txt` 或 `--max-operand 9` 的一位数课程数据。 | 无，仅标准库 |
| `prototype.py` | 正式写纯 C 反向传播之前，用 PyTorch 快速试验结构与训练轮数的原型。默认读取扩展数据。 | `torch` |
| `evaluate_predictions.py` | 逐题调用真正编译出的 `apps/predicting/run/main.exe`，独立复核两数题和 3~5 数多步题，不参与训练。 | 无，仅标准库 |
| `plot_training.py` | 从 `docs/实验数据/1m_training_log.csv` 选择一个阶段（默认 phase 1），画成损失与留出准确率曲线（含多步题曲线）。 | `matplotlib` |
| `monitor_training.py` | 读取当前训练日志；`--wait-new-eval` 可作为“出现下一条评测记录”的唤醒器，不修改训练。 | 无，仅标准库 |
| `merge_training_logs.py` | 可选的日志工具：把分阶段训练的 CSV 日志按 epoch 偏移合并后交给 plot_training.py。 | 无，仅标准库 |
| `visualize_1m_runs.py` | 从合并日志生成四面板总览图（`docs/note/figs/`）以及评测点、阶段汇总 CSV（`docs/实验数据/`）。 | `matplotlib` |
| `visualize_token_embeddings.py` | 读取最终权重的词嵌入矩阵，生成数值热图与 PCA 散点图（`docs/note/figs/token_embeddings.png`）。 | `matplotlib`、`numpy` |

从项目根目录优先使用 Makefile 目标：

```powershell
mingw32-make data                                  # 重建 expanded 与 stage0 数据
mingw32-make evaluate                             # 原始模型，完整扩展留出集
mingw32-make evaluate-verified                    # 启用精确校验后的计算器
mingw32-make -C apps/training evaluate-course     # 原始模型，课程留出集
mingw32-make plot                                 # 从合并日志 phase 1 画 docs/note/figs/training_curve.png
mingw32-make -C apps/training tools-check         # Python 工具语法检查
mingw32-make -C apps/training prototype           # 可选 PyTorch 原型
mingw32-make monitor                              # 抽查当前训练日志
mingw32-make wait-eval                            # 等到下一次评测写入 CSV 后返回
mingw32-make visualize-1m                         # 1M 全阶段总览图 + docs/实验数据/汇总 CSV
mingw32-make -C apps/training visualize-embeddings  # 由最终权重重画词嵌入热图/PCA 图
```

也可以用 `EVAL_MODEL=...` 指定另一份权重，例如比较某个训练快照。脚本也可以从项目根目录直接运行（路径见脚本文件头）；无论直接运行还是经 Makefile，数据、模型、预测程序、日志和图片的默认位置都一致。

数据生成规则见 `generate_dataset.py` 文件头：原数据里第二条多步示例 `1 + 2 * 3 = 1 + 5 = 6` 本身有算术错误，正确化简应为 `1 + 2 * 3 = 1 + 6 = 7`，因此它会被校验器跳过；第一条 `1 + 2 + 3` 示例合法并保留。

`evaluate_predictions.py` 默认给 `main.exe` 传 `--no-verify`，统计的是原始 Transformer；加 `--verified` 才统计启用精确校验后的计算器结果。`prototype.py` 的绝对位置嵌入长度、随机初始化顺序和学习率调度细节与最终 C 实现略有不同，所以它不是 C 权重的生成器，也不是结果完全一致的复刻；C 程序的梯度正确性由 `common_lib/source/tests/test_gradient.c` 的有限差分检查负责（同时覆盖 ReLU 与 Softplus）。
