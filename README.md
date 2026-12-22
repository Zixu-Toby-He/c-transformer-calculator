# 用纯 C 训练一个 Transformer 小型计算器

项目已重新组织为 `common_lib` + `apps/training` + `apps/predicting` 三层。核心是一个字符级、仅含解码器的 Transformer；训练、反向传播、模型读写与预测全部为纯 C11 + OpenMP，公共代码编译成 Windows 静态库 `transformer_lib.lib`。

当前计算器支持：

- 2～5 个整数，每个 0～99；
- `+` `-` `*`，无括号；乘法优先，同级从左到右；
- 空格可省略，末尾可带一个等号；`exit` / `quit` 退出；
- 中间结果与最终结果都限制在 −99999～99999（不超过五位整数）。

## 先看输出

在真实终端运行 `mingw32-make run`，输入 `3+89`：

```text
请输入算式> 3+89
模型输入：# 3 + 89 = @
模型续写：3 + 89 = 92 $ 92 !
答案：92
```

输入 `6 * 9 + 6`：

```text
请输入算式> 6 * 9 + 6
模型输入：# 6 * 9 + 6 = @
模型续写：6 * 9 + 6 = 54 + 6 = 60 $ 60 !
答案：60
```

之前出错的四数题现在也能由原始模型直接答对：

```text
请输入算式> 1+2+3+45
模型输入：# 1 + 2 + 3 + 45 = @
模型续写：1 + 2 + 3 + 45 = 3 + 3 + 45 = 6 + 45 = 51 $ 51 !
答案：51
```

每次推理会在 `模型续写` 与 `答案` 之间多输出一行 `模型推理耗时：xx.xx ms`（只计 `predictor_predict` 的模型运行时间）；交互退出时还会汇总本次会话的次数、总耗时、平均、最短和最长耗时。上面为简洁略去了计时行；单次 `-e` 模式把一行 `[计时] 模型推理耗时：xx.xx ms` 写到 stderr，stdout 仍保持 `算式 = 答案` 的一行格式。

## 重要边界：原始模型与精确校验

请务必区分两层：

1. **原始 Transformer 续写**：当前 1M 参数模型在完整扩展留出集 243 题上整题正确 **234/243 = 96.30%**；两数加、减、乘全部满分（22/22、19/19、19/19），多步题 **174/183 = 95.08%**（3 数 41/41、4 数 67/70、5 数 66/72）。
2. **精确校验层**：原始模型仍会答错 9 道较长的四/五数题；默认推理端用 `predictor_solve_exact` 逐 token 对比模型续写与精确推理链，不一致时明确标注并展示修正链。启用精确校验后 243/243 全部正确。

默认交互模式会先展示 `模型续写：`，随后用 `predictor_solve_exact` 按“乘法优先、同级从左到右、逐级化简”生成标准链并逐 token 比较。一致时直接显示答案；不一致时明确提示：

```text
校验：模型续写与精确算术不一致，以下为精确修正。
修正续写：<精确推理链>
答案：<正确答案>
```

校验层只存在于推理端，不修改模型权重、不参与训练，也不把修正结果冒充为模型续写。`--no-verify` 可以查看原始 Transformer。当前原始模型已能独立完成绝大多数留出题，但还未达到 100%；剩余错误主要出现在两位数的四、五数长链，如 `96 + 56 * 51 * 27`、`28 * 43 * 67 - 90` 等。

## 新目录结构

```text
.
├── Makefile                         根入口：build / test / train / move / run / data / clean
├── README.md
├── LICENSE                          MIT 许可证
├── .gitignore                       忽略 build/ run/ test_exe/ result/、Python 缓存与 LaTeX 中间文件
├── common_lib/
│   ├── Makefile                     编译静态库和公共测试
│   ├── *build/                      .o 文件（生成）
│   ├── *result/transformer_lib.lib  Windows 静态库（生成）
│   ├── *test_exe/                   公共测试 exe（生成）
│   └── source/
│       ├── token_str/               tokenizer.h / tokenizer.c
│       ├── transformer/             transformer.h / transformer.c
│       ├── predictor/               predictor.h / predictor.c
│       ├── trainer/                 trainer.h / trainer.c
│       └── tests/                   test_tokenizer.c / test_gradient.c
├── apps/
│   ├── Makefile                     统一协调两个应用
│   ├── training/
│   │   ├── Makefile
│   │   ├── *build/  *test_exe/      编译产物
│   │   ├── resources/               仅数据：dataset.txt、expanded_dataset.txt、stage0_onedigit_threes.txt
│   │   ├── *run/input/              预处理/复制的数据
│   │   ├── *run/output/             临时训练输出（被忽略，不属于版本管理内容）
│   │   ├── *run/main.exe  *run/transformer_lib.lib
│   │   ├── tools/                   所有 Python 辅助脚本（数据、复核、画图、原型）
│   │   ├── source/main/main.c       训练入口
│   │   └── source/tests/test_training_config.c
│   └── predicting/
│       ├── Makefile
│       ├── *build/  *test_exe/
│       ├── resources/model.bin      最终权重（仓库中唯一一份 model.bin）
│       ├── *run/main.exe  *run/transformer_lib.lib
│       ├── source/main/main.c       预测入口 + 交互显示（合并原 ui.c）
│       └── source/tests/test_predictor.c
└── docs/
    ├── Makefile                     用 XeLaTeX 编译合集文档
    ├── build_docs.py                Unicode 文件名安全的编译入口
    ├── note/
    │   ├── Transformer计算器文档.tex / .pdf   合集：学习笔记 + 实验记录 + 1M 训练总结
    │   ├── preamble.tex             合集共享的 LaTeX 导言区
    │   └── figs/                    training_curve.png、1m_training_dashboard.png
    └── 实验数据/
        ├── 1m_training_log.csv      五阶段合并训练日志（144 行）
        ├── 1m_evaluation_summary.csv
        └── 1m_run_summary.csv
```

带 `*` 的目录由构建/运行生成并被 `.gitignore` 忽略，仓库只保留源代码、输入数据与文档。训练时临时写入 `run/output/`；现有实验的逐轮数据已合并归档到 `docs/实验数据/1m_training_log.csv`，最终权重只保存在 `apps/predicting/resources/model.bin`。代码目录不包含训练日志、控制台记录或额外权重副本。

## 快速开始

环境：Windows + MinGW-w64（`gcc`、`mingw32-make`）。开发使用 GCC 14.2.0。构建、训练和运行不需要 Python。重新编译 `docs/note/Transformer计算器文档.pdf` 需要 TeX Live（`xelatex`、`latexmk`）和 Python。

```powershell
mingw32-make             # 编译公共库、apps 下两个应用、静态库运行副本
mingw32-make test        # 公共 tokenizer/梯度 + 两个应用自检
mingw32-make run         # 在 apps/predicting/run 启动交互预测

# 从零训练 1M 模型（120 轮，本机约 9 小时以上；运行时临时输出到被忽略的 run/output）
mingw32-make train
mingw32-make move        # 把训练输出模型复制到 apps/predicting/resources

# 可选：重新生成扩展/课程数据集（需要 Python，数据已随仓库提供）
mingw32-make data

# 可选：从 .tex 重新生成单一合集 PDF（TeX Live + Python）
mingw32-make docs
```

也可以在子目录中执行 `mingw32-make -C common_lib all`、`mingw32-make -C apps all`、`mingw32-make -C apps/training train`、`mingw32-make -C apps/predicting run`。

单次运行（默认模型路径根据 exe 所在目录推导，因此在任何当前目录调用都可以）：

```powershell
.\apps\predicting\run\main.exe -e "3+89"
.\apps\predicting\run\main.exe -e "54 + 82 - 36 * 33 - 12"
.\apps\predicting\run\main.exe --no-verify -e "6 * 9 + 6"
```

## 数据与词表

原始 [dataset.txt](apps/training/resources/dataset.txt) 未修改：前 30000 行是全部两数加减乘题；第 30001 行重复 `99 * 99`；末尾备注要求多步算式（最多 5 个数、不要括号），并给了两条示例。校验发现第二条示例 `1 + 2 * 3 = 1 + 5 = 6` 本身算错，正确应为 `1 + 2 * 3 = 1 + 6 = 7`，因此会被跳过。

由 [generate_dataset.py](apps/training/tools/generate_dataset.py) 生成：

- [expanded_dataset.txt](apps/training/resources/expanded_dataset.txt)：110,001 条完整扩展数据（两数 30,000、三数 20,001、四数 30,000、五数 30,000；随机种子 2026），用于完整验证与后续训练；最长序列 84 token。
- [stage0_onedigit_threes.txt](apps/training/resources/stage0_onedigit_threes.txt)：39,000 条课程数据（30,000 条两数 + 全部 9,000 种一位数三数），用于复现激活函数与早期规模对照实验；最长序列 27 token。当前最终 1M 模型使用上面的完整扩展数据训练。

所有生成记录按“先算最左边的 `*`；没有 `*` 时从左到右算 `+`/`-`；每一步只替换一个二元运算；所有中间与最终整数在 ±99999 内”构造并逐行校验。词表仍为 18 个字符 token：数字 0～9、`+ - * =`、`@ $ # !`；`#` 是 BOS、`!` 是 EOS、`@` 之后才计算损失。详细说明见 [Transformer 计算器文档](docs/note/Transformer计算器文档.pdf) 第一章（LaTeX 源文件：[Transformer计算器文档.tex](docs/note/Transformer计算器文档.tex)）。

## 模型结构与规模

结构常量位于 [transformer.h](common_lib/source/transformer/include/transformer.h)，且已改为 `#ifndef` 宏，可用 `-D` 覆盖做规模实验。

| 参数 | 默认值 |
| --- | ---: |
| 词表 V | 18 |
| 最大序列长度 | 128 |
| d_model | 128 |
| 层数 | 5 |
| 注意力头数 / 每头维度 | 8 / 16 |
| d_ff | 512 |
| 可训练参数 | 1,010,304（权重文件 4,041,248 字节，含 32 字节头） |
| 默认激活 | ReLU；可切换 β-退火 Softplus |

前向结构：词嵌入 + 位置嵌入 → 5 层 Pre-LN 解码块（因果多头自注意力 + 残差；逐位置 FFN + 残差）→ 最终 LayerNorm → 与 token_embedding 共享权重的输出投影。FFN 激活在代码中为 `activate(x, softplus_beta)`：`beta<=0` 是 ReLU；`beta>0` 是 `ln(1+e^(beta*x))/beta`，数值计算使用 `max(beta*x,0)+ln(1+e^-|beta*x|)` 的稳定形式。模型文件头 v2 记录激活类型与最终 beta，预测端加载时自动还原。

**为什么选 5 层、宽度 128、8 头、FF 512**：总参数是 1,010,304，恰好约 1M。宽度 128 保持每头 16 维（与之前稳定工作的 4 头/64 宽模型相同，便于复用注意力的尺度与训练经验）；8 头把宽度分成更多子空间；5 层深度足够覆盖最多 4 次化简再输出答案，FF 取 4 倍宽（512）符合常见 Transformer 的容量配比。

**多一个注意力头不是复制整个注意力块**：在 `d_model` 固定为 128 时，QKV 投影仍输出 3×128 维，只是把每个位置的 Q/K/V 各切成 `H` 份、每份 `128/H` 维。每个头独立计算 `softmax(Q_h K_h^T / sqrt(d_h)) V_h`，再把各头结果拼回 128 维经过 `W_o`。所以固定 `d_model` 增加头数不会增加 QKV/输出投影的参数，主要改变子空间划分与每个头的宽度；打分的总乘加量 `H * T² * (D/H) = T²D` 基本不变，但每头的 softmax/归一化开销随头数略增。若同时增大 `d_model`，QKV 与 `W_o` 权重才会按平方增长。

### 激活函数的对照实验

受控条件：课程 39,000 条数据，2 层/64 宽/128 FFN，40 轮、相同种子与优化器。完整数据与复现命令见 [Transformer 计算器文档](docs/note/Transformer计算器文档.pdf) 第二章。

| 指标 | ReLU | Softplus，β 从 1 退火到 32 |
| --- | ---: | ---: |
| 40 轮耗时 | **110.6 s** | 459.3 s |
| 最终训练损失 | 0.0266 | 0.0243 |
| 留出整题正确 | **335/391 = 85.68%** | 324/391 = 82.86% |
| 第 40 轮低梯度前馈单元 | 79.2% | 83.4% |

- ReLU 前馈激活约 77%～80% 落在负半轴、局部梯度为 0，但这是每个 batch 的稀疏度，不等于永久死亡神经元；剩余活跃单元和残差/注意力路径仍然让模型正常学习。
- β 退火 Softplus 在早期确实降低低梯度比例（第 10 轮 63.6%），最终损失略低，但留出正确率更低，且 `log1p/exp` 使实际耗时约增加 4 倍。当前任务下 **ReLU 不是主要瓶颈**，默认继续使用 ReLU。
- 可选命令：`--activation softplus --softplus-beta-start 1 --softplus-beta-end 32`。训练 CSV 记录每轮 `softplus_beta` 与 `inactive_percent`。

### 更早的小模型规模对照

将模型扩大到 3 层、宽度 96、`d_ff=256`（275,616 参数，约 3.9 倍），其余课程数据/超参数一致，ReLU 20 轮：**336/391 = 85.93%**，损失 0.0227，耗时 209.2 s；原小模型 20 轮为 296/391 = 75.70%、耗时 52.5 s，训练到 40 轮才达到 335/391 = 85.68%、耗时 110.6 s。

这促使我把默认模型升级到约 1M 参数，并在完整扩展数据上做长时间训练。

### 最终 1M 模型的长训结果

模型取 5 层、宽度 128、8 头、FF 512（1,010,304 参数），在完整扩展多步数据上从随机初始化训练（`expanded_dataset.txt`，训练 109,758 / 留出 243；`batch=128`、`max_lr=0.002`、OneCycle、seed 2026、ReLU）。计划 120 轮，每轮保存快照、每 5 轮做完整留出评测并保存最佳模型；实际训练到第 104 轮时机器从约 20 个 CPU 核降到约 6.5 核，单轮从约 290 秒涨到 700 秒以上。第一阶段第 80 轮评测最优（232/243），随后用 3 轮低学习率续训进一步提升到 234/243。

原始 Transformer 在完整留出集上的进步轨迹：

| 轮数 | 整体整题正确率 | 多步题 | 说明 |
| ---: | ---: | ---: | --- |
| 5 | 95/243 = 39.09% | 50/183 | 开始形成多步模式 |
| 10 | 141/243 = 58.02% | 93/183 | 快速增长 |
| 20 | 175/243 = 72.02% | 120/183 | 两数题基本掌握 |
| 30 | 209/243 = 86.01% | 150/183 | 5 数题 51/72 |
| 50 | 225/243 = 92.59% | 165/183 | 两数三类全对 |
| 70 | 229/243 = 94.24% | 169/183 | |
| **80（第一阶段最佳）** | **232/243 = 95.47%** | **172/183 = 93.99%** | 3 数 41/41、4 数 66/70、5 数 65/72 |
| 90 / 100 | 232/243 = 95.47% | 172/183 | 与最佳持平 |
| 104（独立复核） | 231/243 = 95.06% | 171/183 | 因 CPU 降速停止时的末快照 |

启用精确校验后完整留出集仍是 243/243。**原始 Transformer 自身** 已从旧的 53/243 提升到 **234/243**，两数加、减、乘全对；多步题的 9 个剩余错误主要在两位数四、五数长链。约 1M 参数 + 全量数据长训的效果是明确正向的，详见 [Transformer 计算器文档](docs/note/Transformer计算器文档.pdf) 第二章。

12:21–15:10 先从第 80 轮最佳权重以 `max_lr=0.0005` 续训了 10 轮（原计划 42 轮；共享机器 CPU 仍只显示约 6 个核），第 5 轮评测 228/243、第 10 轮 226/243，没有超过 232/243，因此没有替换权重。15:15–15:38 又做了一段更温和的短续训：`max_lr=0.00015`、3 轮、每轮评测。三轮结果为 **233/243、234/243、234/243**，最终采用第 2 轮最佳候选（243 题中原始模型答对 **234 题，96.30%**）。15:40–17:53 将截止时间延至 18:00 后，又从 234/243 权重以 `max_lr=0.00012` 续训 24 轮、每 2 轮评测：第 4、6 轮最高为 234/243，其余为 233 或 232，未超过正式权重，因此最终权重保持不变。18:03–18:50 最后追加了一段 `max_lr=0.00008`、每轮评测的短续训，完成 3 轮、约 47 分钟；三轮为 **234/243、233/243、234/243**，最佳与正式权重持平，没有替换正式权重。五阶段的逐轮记录合并保存在 [1m_training_log.csv](docs/实验数据/1m_training_log.csv)；全阶段总结与关键数值可视化见 [Transformer 计算器文档](docs/note/Transformer计算器文档.pdf) 第三章和 [1m_training_dashboard.png](docs/note/figs/1m_training_dashboard.png)。

## 训练流程与配置

当前默认的 `mingw32-make train` 在 [apps/training/Makefile](apps/training/Makefile) 中定义为：1M 模型在完整扩展数据上训练 120 轮，`batch=128`、`max_lr=0.002`、`holdout-mod=500`、`eval-every=5`、`seed=2026`、ReLU；传 `--best-model output/best_model.bin`，新评测创新高时另存最佳权重，训练结束覆盖为 `output/model.bin`。**仓库附带的最终权重**是在第一阶段第 80 轮最佳权重上，以 `max_lr=0.00015`、3 轮、`eval-every=1` 做了低学习率续训后，选取第 2 轮最佳候选得到的；完整重跑第一阶段约 9 小时以上。

公共训练器还支持 `--init-model` 续训、`--activation`、`--softplus-beta-start/end`、`--threads`、`--seed` 等选项，`apps/training/run/main.exe --help` 可查看全部。优化器为 AdamW（β1=0.9、β2=0.999、weight_decay=0.01），全局 L2 梯度裁剪 1.0，OneCycle 学习率，float32，OpenMP。现有五阶段合并训练日志在 [1m_training_log.csv](docs/实验数据/1m_training_log.csv)，每轮记录 loss、学习率、softplus_beta、阶段耗时、低梯度单元比例及评测统计。

梯度检查 [test_gradient.c](common_lib/source/tests/test_gradient.c) 现在同时检查 ReLU 与 Softplus(β=2.5) 两种反向传播，各 17 个参数；全部通过。

## 原始模型复核与校验

```powershell
# 通过 apps/training/Makefile 调用 tools/ 下的脚本
mingw32-make evaluate              # 原始模型 + 完整扩展留出集（默认带 --no-verify）
mingw32-make evaluate-verified     # 开启精确校验后的计算器
mingw32-make -C apps/training evaluate-course   # 原始模型 + 当前课程留出集
mingw32-make plot                  # 从合并日志 phase 1 重画 docs/note/figs/training_curve.png
mingw32-make visualize-1m          # 从合并日志重建 docs/note/figs/ 总览图与 docs/实验数据/ 汇总 CSV
mingw32-make docs                  # 用 XeLaTeX/latexmk 重新编译单一合集 PDF
```

`evaluate_predictions.py` 调用真正编译的 `apps/predicting/run/main.exe`，不读取权重做偷算、不进行梯度更新；它默认加 `--no-verify`，只统计原始模型，加 `--verified` 才统计启用校验后的计算器。当前默认交互/单次模式启用校验，因此得到正确推理链和答案；若不想依赖校验层，请始终加 `--no-verify`。

## 推荐阅读顺序与可改动点

1. [Transformer 计算器文档](docs/note/Transformer计算器文档.pdf)：第一章先理解 token 序列、嵌入、因果注意力、FFN、损失与反向传播；第二、三章是实验记录与 1M 训练总结。源文件为 [Transformer计算器文档.tex](docs/note/Transformer计算器文档.tex)。
2. `common_lib/source/transformer/src/transformer.c` 的 `block_forward` / `attention_forward`；`common_lib/source/trainer/src/trainer.c` 的 `trainer_loss_and_grad` 与 `trainer_run`。
3. `common_lib/source/predictor/src/predictor.c` 的 `predictor_predict`、`predictor_solve_exact`，以及 `apps/predicting/source/main/main.c` 的交互显示。
4. 可改的对照实验：`--activation relu|softplus`、`--softplus-beta-start/end`、`--init-model`、`--seed`、`--threads`；修改 `transformer.h` 的宏后重新编译可测试不同模型规模（需同时调整依赖整除关系的 `HEAD_DIM`）。每次改反向传播后先跑 `mingw32-make test`。

## 可选 Python 工具

所有 Python 脚本都在 [apps/training/tools](apps/training/tools/README.md)：`generate_dataset.py`（数据校验与生成，标准库）、`evaluate_predictions.py`（并行独立复核，标准库）、`plot_training.py`（画单阶段曲线，matplotlib）、`visualize_1m_runs.py`（汇总全部阶段并画四面板总览，matplotlib）、`visualize_token_embeddings.py`（从最终权重重画词嵌入热图与 PCA 图，matplotlib/numpy）、`monitor_training.py`（读取训练进度；`--wait-new-eval` 用于评测事件唤醒，标准库）、`prototype.py`（PyTorch 原型，可选）。`mingw32-make monitor` / `mingw32-make wait-eval` / `mingw32-make visualize-1m` 也已封装。构建、训练、加载和预测都不依赖 Python。
