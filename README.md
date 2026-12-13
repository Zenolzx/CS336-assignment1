# 从分词器到语言模型：五阶段实验

本仓库是基于 Stanford CS336 Assignment 1 的课程版。你将补齐关键算法，逐步得到一个可以训练、恢复和生成文本的语言模型。Python/PyTorch 的工程框架、测试接线、数据管理和日志工具已经提供。课程平台已经配置环境，无需重新安装。

**所有阶段在同一个分支、同一套代码中完成。后面的阶段直接调用你前面写的实现，没有附带前面阶段的答案。** 每完成一个阶段提交一次 Git commit；如需标记提交，可使用 `m1-submission` 等 tag，不必切换 milestone 分支。

## 从哪里开始

作业说明 PDF：[中文翻译版](cs336_assignment1_basics_zh_cn.pdf) · [英文原版](cs336_assignment1_basics.pdf)。阅读时可结合下方各阶段实验说明；本课程的必做与选做范围以五份实验说明为准。

| 阶段 | 实验说明 | 待填写代码 | 阶段能力 |
|---|---|---|---|
| M1 文本变成 token | [M1](docs/m1_tokenizer.md) | [A版](tokenizer_lab_code/naive.py)、[编码器](tokenizer_lab_code/tokenizer.py) | 小语料 BPE 训练、编码解码 |
| M2 token 变成预测 | [M2](docs/m2_transformer.md) | [基础层](transformer_lab_code/layers.py)、[Attention](transformer_lab_code/attention.py)、[模型](transformer_lab_code/model.py) | Transformer 前向、因果性与梯度 |
| M3 让参数学习 | [M3](docs/m3_optimization.md) | [损失](training_lab_code/losses.py)、[优化器](training_lab_code/optimizer.py) | 交叉熵、AdamW、调度、裁剪 |
| M4 训练并生成 | [M4](docs/m4_training.md) | [数据采样](training_lab_code/data.py)、[训练核心](training_lab_code/student.py)、[采样](generation_lab_code/sampling.py) | 可恢复训练、验证、文本生成 |
| M5 优化与研究 | [M5](docs/m5_experiments.md) | 自己的模型与 [配置](configs) | 基线与改动方案的受控实验 |

先读 [PDF 接口与 TODO 对照表](docs/pdf_interfaces.md) 和 [课程约定、环境与阶段验收](docs/course_guide.md)。构造参数、方法名与输入输出直接对应原 PDF 的橙黄色作业框。

```sh
# 从仓库根目录运行。设施检查不调用学生 TODO。
uv run python -m lab_tools.check --support

# 完成哪个阶段，运行哪个命令；默认回归此前所有必做阶段。
uv run python -m lab_tools.check m1
uv run python -m lab_tools.check m2
uv run python -m lab_tools.check m3
uv run python -m lab_tools.check m4
uv run python -m lab_tools.check m5
```

未填写的 TODO 抛出 `NotImplementedError` 是正常状态。M1 验收不会收集 M2–M5 的测试；选做的增量 BPE 不影响后续必做验收。不要通过删除测试、标记跳过或硬编码测试输出取得通过。

M4/M5 的上述命令只验证代码；正式提交还需加 `--submission` 检查实验产物，详见对应说明。`--only` 用于仅调试当前阶段，不替代正式的累计验收。

## 文件导航

- `tokenizer_lab_code/`：M1 的实现，后续继续使用。
- `transformer_lab_code/`：M2 模型，也是 M4/M5 真正训练的模型。
- `training_lab_code/`：M3 算法、M4 训练核心与已提供的数据/恢复设施。
- `generation_lab_code/`：M4 自回归采样。
- `lab_tools/`：已经接好的命令入口，不要求从零编写工具。
- `configs/`：debug、短训练、正式实验和原规模选做配置。
- `templates/`：报告和实验提交清单模板。
- `milestone_tests/`、`tokenizer_lab_tests/`：课程验收；`tests/`：原测试与已接好的 adapters。
- `var/`：运行结果、数据和 checkpoint，已被 Git 忽略。

根目录 `test.py` 和 `tests/parallel_tokenizer.py` 是保留的早期原型，不是正式入口。公开接口对照原始 [作业 PDF](cs336_assignment1_basics.pdf) 的橙黄色作业框；本课程以五份实验说明的必做/选做边界为准。

## 提交与实验记录

每阶段保留代码版本、配置与真实运行记录。后续实验继续调用前面完成的实现。

正式训练用平台发放的 tokenizer 与配套数据；本地 demo 可通过自己的 M1 实现生成。数据/tokenizer 不配套时框架会报错。配置含义和实验记录方法见 [配置说明](docs/resources.md)。配置中的数值是可调整的示例。

`python -m lab_tools.submit` 会先验收再打包。不要直接运行全仓库 pytest 作为阶段验收，原测试还包含课程未要求的速度门槛与平台相关测试。

## 来源

基于 Stanford CS336 的 [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)。原始许可证保留于 [LICENSE](LICENSE)。课程版增加中文引导、填空框架和分阶段验收，保留核心算法的学习任务。

## 本次作业的代码改动

基于课程框架 `3b96687`。以下按阶段列出修改的 11 个 Python 文件，以及新增的 6 个实验脚本。

| 阶段 | 修改文件 | 完成内容 |
|---|---|---|
| M1 | [naive.py](tokenizer_lab_code/naive.py) | 相邻对计数、选择和合并 |
| M1 | [tokenizer.py](tokenizer_lab_code/tokenizer.py) | 合并顺序与分词器编解码相关实现 |
| M1 扩展 | [incremental.py](tokenizer_lab_code/incremental.py) | 倒排索引、局部计数与索引更新 |
| M2 | [layers.py](transformer_lab_code/layers.py) | Linear、Embedding、RMSNorm、SwiGLU、softmax |
| M2 | [attention.py](transformer_lab_code/attention.py) | RoPE、缩放点积注意力和因果多头注意力 |
| M2 | [model.py](transformer_lab_code/model.py) | Pre-Norm 残差块和语言模型前向传播 |
| M3 | [losses.py](training_lab_code/losses.py) | 交叉熵及目标位置分数 |
| M3 | [optimizer.py](training_lab_code/optimizer.py) | AdamW、预热与余弦调度、全局梯度裁剪 |
| M4 | [data.py](training_lab_code/data.py) | 采样与错位的输入和目标 |
| M4 | [student.py](training_lab_code/student.py) | 前向损失、梯度累积更新、验证损失加权 |
| M4 | [sampling.py](generation_lab_code/sampling.py) | 末位置分数、温度缩放、top-p 保留规则 |

### 新增的研究脚本

| 文件 | 用途 |
|---|---|
| [词表评测](var/m1_vocab_size_study/evaluate.py) | 对相同 TinyStories 故事比较 4096 与 10000 词表 |
| [线索题复验](var/m5_clue_checkpoints/protocol.py) | 构造划分、训练、验证集选择检查点、留出集评分 |
| [唐宋诗模型](var/poetry/tangsong20.py) | 正文去重、字符词表、从头训练与采样 |
| [P1](var/poetry/p1/evaluate.py) | 首句续诗、韵脚、重复和训练文本匹配评测 |
| [P2、P4、P7](var/poetry/p247.py) | 诗体与对句训练、约束解码 |
| [P5](var/poetry/p5.py) | 意象和属性训练、重复惩罚与候选评分 |

另新增 [M5 阶段报告](docs/m5_report.md)，保留首轮实验记录，本次更新 README。训练入口 `lab_tools/train.py`、检查点工具 `training_lab_code/checkpoint.py`、测试框架沿用课程实现。阶段验收按本页前文执行。

### 复现实验的边界

脚本保留原目录以便解析路径。运行时从仓库根目录启动，设置 `PYTHONPATH=.`。实验数据、模型权重、历史运行目录和外部依赖不随源码发布。M1 对照依赖已有分词缓存和词表，线索题依赖已有 TinyStories 分词器。

古诗实验使用 chinese-poetry 唐宋诗正文。预训练脚本从 `var/poetry/tang-five.B6OFLI/corpus/chinese-poetry.zip` 读取原始压缩包。后续评测及训练还需平水韵表 `var/poetry/p1/rhyme.json`、jieba 0.42.1、opencc-python-reimplemented 0.1.7 和 pydivsufsort 0.0.23。P1 和 P2 从唐宋基座权重开始，P4 接续 P2，P7 对 P4 约束解码。P5 使用 `var/poetry/p247/full-cbow68yx/P4.pt` 及同目录词表。重新训练生成的目录名可能不同，需对应实际运行目录。
