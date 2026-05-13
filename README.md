# 语言模型高效推理实验：Baseline vs PyramidKV

Author：黄悠然  524120910188

这里是大作业“完成语言模型高效推理”中的个人部分实验，对比了 `EleutherAI/pythia-70m` 在普通 Dense Attention KV cache 与 PyramidKV 风格动态 KV cache 压缩下的推理性能和 PPL。

## 1. 实验内容

- 模型：`EleutherAI/pythia-70m`
- 数据集：
  - `wikitext`：`wikitext-2-raw-v1` validation split
  - `pg-19`：validation split，streaming 读取长文本
- 方法：
  - `baseline`：不压缩 KV cache
  - `pyramidkv`：prefill 后基于 attention importance 对每层 KV cache 做无训练动态压缩
- 指标：
  - PPL：困惑度
  - TTFT：Time To First Token，秒
  - TPOT：Time Per Output Token，毫秒/token
  - Throughput：tokens/sec
  - 峰值显存：MB，CPU 环境下显示为 0
  - FLOPs：脚本内给出 attention FLOPs 的相对估算值

## 2. 安装依赖

建议使用 Python 3.10+。如果有 NVIDIA GPU，请先根据本机 CUDA 版本安装对应 PyTorch。

```bash
pip install torch transformers datasets accelerate sentencepiece protobuf pandas
```

如果你使用 CPU 也可以运行，但 2048/4096 长上下文实验会明显更慢。

## 3. 运行方式

在当前目录运行：

```bash
python run_experiment.py --input_length 2048 --generate_length 256 --ppl_eval_tokens 256 --runs 3 --budget_ratios 0.2 0.3 0.5
```

只跑 wikitext 做快速测试：

```bash
python run_experiment.py --datasets wikitext --input_length 2048 --generate_length 64 --ppl_eval_tokens 64 --runs 1 --budget_ratios 0.3
```

4096 token 输入实验：

```bash
python run_experiment.py --input_length 4096 --generate_length 256 --ppl_eval_tokens 256 --runs 3 --budget_ratios 0.2 0.3 0.5
```

结果会保存到：

- `results/results.csv`
- `results/results.json`

## 4. PyramidKV 实现说明

我们尝试安装并检查了 `kvpress`，其中确实包含 `PyramidKVPress`，但该库默认面向 Llama/Qwen/Mistral 等结构，hook 路径使用 `model.model.layers[*].self_attn`，不能直接作用于 `EleutherAI/pythia-70m` 的 GPT-NeoX 结构。因此我参考了 `kvpress` 的 PyramidKV 思路，针对 GPT-NeoX 手动实现 layer-wise KV cache 压缩：

1. 对完整输入执行一次 prefill，并设置 `output_attentions=True`。
2. 对每一层 attention，按照 SnapKV/PyramidKV 的标准打分方式，取最后 `score_window` 个 query 对窗口之前历史 token 的注意力，沿 query 维度求平均，并使用 `kernel_size` 的 1D average pooling 平滑 importance。
3. 使用金字塔式 layer-wise budget：低层保留更多 KV token，高层保留更少 KV token，同时让所有层的平均保留比例等于命令行指定的 `budget_ratio`。
4. 最近 `score_window` 个 token 会补最高 importance，保证观察窗口不被剪掉；同时每层强制保留第一个 token 和最近 `recent_size` 个 token，其余位置按 importance top-k 选择。
5. 压缩后的 `past_key_values` 用于后续 autoregressive decode。
6. 解码时显式传入 `position_ids`，避免压缩 KV 后位置编号被错误重置为压缩后的 cache 长度。
7. 为支持不同层不同 KV 长度，脚本对 GPT-NeoX eager attention 做了最小运行时 patch：每层 attention 根据该层实际 key 长度裁剪 causal mask，避免 HuggingFace 默认统一 mask 与 layer-wise cache 长度不匹配。

例如 `input_length=2048`、`budget_ratio=0.3`、6 层模型时，各层预算为 `[1164, 944, 724, 504, 284, 64]`，体现低层缓存多、高层缓存少的 PyramidKV 核心思想。

## 5. 指标解释

- PPL：使用前 `input_length` token 作为上下文，对后续 `ppl_eval_tokens` token 做 teacher-forcing 逐 token NLL 评估。
- TTFT：包含 prefill、PyramidKV 压缩以及第一个 token 选择的时间。
- TPOT：生成第 2 到第 `generate_length` 个 token 的平均耗时。
- Throughput：总生成 token 数 / 总生成耗时。
- 峰值显存：使用 `torch.cuda.max_memory_allocated` 记录。
- KV Cache Memory：prefill 后、decode 前实际传入解码阶段的 KV cache 张量大小，能直接反映压缩比例。
- FLOPs：估算 attention 相关 FLOPs，用于相对比较，不等同于完整模型总 FLOPs。

## 6. 实验结果

本机实验环境（RTX 4060 Laptop GPU）下，输入长度为 2048，生成长度为 256，每个设置运行 3 次取平均值，结果如下。

| Dataset | Method | Budget | PPL | TTFT (s) | TPOT (ms/token) | Throughput (tok/s) | Peak Memory (MB) | KV Cache (MB) | Attention FLOPs (G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wikitext | baseline | 100% | 41.5484 | 0.0693 | 4.62 | 205.45 | 730.6 | 48.0 | 28.991 |
| wikitext | PyramidKV | 50% | 42.7921 | 0.0742 | 4.73 | 200.08 | 1536.9 | 24.0 | 27.380 |
| wikitext | PyramidKV | 30% | 43.4741 | 0.0795 | 4.67 | 201.76 | 1518.8 | 14.4 | 26.736 |
| wikitext | PyramidKV | 20% | 45.0023 | 0.0769 | 4.58 | 205.65 | 1515.3 | 9.6 | 26.413 |
| wikitext | PyramidKV | 12% | 48.3676 | 0.0750 | 4.41 | 213.53 | 1499.4 | 5.8 | 26.155 |
| pg-19 | baseline | 100% | 45.6332 | 0.0672 | 4.74 | 200.89 | 730.6 | 48.0 | 28.991 |
| pg-19 | PyramidKV | 50% | 45.8728 | 0.0758 | 5.79 | 165.13 | 1536.9 | 24.0 | 27.380 |
| pg-19 | PyramidKV | 30% | 45.8278 | 0.0826 | 6.02 | 158.33 | 1518.8 | 14.4 | 26.736 |
| pg-19 | PyramidKV | 20% | 45.8267 | 0.0813 | 5.32 | 177.92 | 1515.3 | 9.6 | 26.413 |
| pg-19 | PyramidKV | 12% | 45.6798 | 0.0826 | 4.47 | 209.37 | 1499.4 | 5.8 | 26.155 |

说明：当前显存峰值统计的是完整运行过程的 `torch.cuda.max_memory_allocated`，PyramidKV 在 prefill 阶段需要 `output_attentions=True` 来计算 token importance，因此峰值显存包含 attention 权重和压缩过程开销，不只代表压缩后的 decode KV cache 占用。

### 长上下文压力测试

额外测试输入长度 4096、生成长度 512、每个设置运行 1 次。该设置主要用于观察 KV cache 压缩比例和长解码阶段速度。由于 `pythia-70m` 的常用上下文长度为 2048，4096 token 下的 PPL 明显偏高，不建议与 2048 设置的 PPL 直接比较。

| Dataset | Method | Budget | PPL | TTFT (s) | TPOT (ms/token) | Throughput (tok/s) | Peak Memory (MB) | KV Cache (MB) | Attention FLOPs (G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wikitext | baseline | 100% | 4051.3468 | 0.2178 | 4.77 | 192.86 | 1519.4 | 96.0 | 115.964 |
| wikitext | PyramidKV | 50% | 3234.2999 | 0.2296 | 4.98 | 184.50 | 4330.7 | 48.0 | 109.522 |
| wikitext | PyramidKV | 30% | 3608.8656 | 0.2323 | 4.98 | 184.52 | 4293.7 | 28.8 | 106.942 |
| wikitext | PyramidKV | 20% | 3827.4251 | 0.2261 | 4.94 | 186.25 | 4274.6 | 19.2 | 105.656 |
| pg-19 | baseline | 100% | 6734.8710 | 0.2122 | 4.87 | 189.70 | 1519.4 | 96.0 | 115.964 |
| pg-19 | PyramidKV | 50% | 10647.6568 | 0.2307 | 4.91 | 186.79 | 4330.7 | 48.0 | 109.522 |
| pg-19 | PyramidKV | 30% | 11858.8400 | 0.2291 | 5.04 | 182.48 | 4293.7 | 28.8 | 106.942 |
| pg-19 | PyramidKV | 20% | 13951.2245 | 0.2320 | 4.99 | 183.92 | 4274.6 | 19.2 | 105.656 |

### 长文本生成测试

为了进一步观察长生成阶段的表现，额外测试输入长度 2048、生成长度 4096，在 wikitext 上对比 baseline 和 20% budget PyramidKV，每个设置运行 3 次取平均值。

| Dataset | Method | Budget | PPL | TTFT (s) | TPOT (ms/token) | Throughput (tok/s) | Peak Memory (MB) | KV Cache (MB) | Attention FLOPs (G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wikitext | baseline | 100% | 41.5484 | 0.0856 | 4.38 | 227.51 | 830.0 | 48.0 | 77.309 |
| wikitext | PyramidKV | 20% | 47.0928 | 0.0920 | 5.20 | 191.61 | 1510.1 | 9.6 | 36.063 |

该实验中，PyramidKV 的 KV cache 从 48.0 MB 降至 9.6 MB，Attention FLOPs 从 77.309G 降至 36.063G，降低约 53.4%，说明长文本生成时 PyramidKV 能显著减少 attention 理论计算量。不过由于本实验使用的 `pythia-70m` 模型较小，端到端 TPOT 和 Throughput 仍未超过 baseline，说明实际速度还受到模型参数计算、Python/HuggingFace 推理循环和 GPU kernel 调度等因素影响。

### 结果分析

**2048/256 标准设置：**

- Baseline 保留完整 KV cache（48 MB），PPL 最优（wikitext 41.55，pg-19 45.63）。
- PyramidKV 50% 预算时 KV cache 降至 24 MB，PPL 仅轻微上升（wikitext +1.24，pg-19 +0.24），体现较好的质量-效率平衡。
- PyramidKV 30% 预算时 KV cache 降至 14.4 MB，PPL 仍可控（wikitext +1.93，pg-19 +0.19）。
- PyramidKV 20% 预算时 KV cache 降至 9.6 MB，PPL 上升更明显（wikitext +3.45，pg-19 +0.19），但仍在可接受范围。
- PyramidKV 12% 预算属于极限压缩设置，KV cache 进一步降至 5.8 MB，约比 baseline 减少 88%；该设置对 wikitext 已经较为激进，PPL 从 41.55 上升到 48.37，但在 pg-19 上几乎没有质量损失，PPL 仅从 45.63 上升到 45.68。
- pg-19 上 PyramidKV 的 PPL 退化明显小于 wikitext，说明较长文本场景下 KV 压缩的鲁棒性更好。
- 注意到 TTFT、TPOT、Throughput 方面，PyramidKV 相比 Baseline 没有明显优势，这是因为 pythia-70m 是一个比较小的模型，参数计算占比高，KV attention 不是主要瓶颈。并且输出长度还不够长，而 KV cache 主要影响Decode阶段，生成长度越长，优势越明显。
- 峰值显存 PyramidKV 约为 Baseline 的 2 倍（~1515-1537 MB vs ~731 MB），原因是 `output_attentions=True` 在 prefill 阶段保存了完整 attention 矩阵。

**4096/512 长上下文压力测试：**

- 该设置下 PPL 整体偏高，因为 `pythia-70m` 训练上下文主要为 2048 token，4096 已超出稳定范围。
- KV cache 压缩比例与 2048 设置一致：Baseline 96 MB，50%/30%/20% 预算分别降至 48/28.8/19.2 MB。
- 长解码阶段（512 token）TPOT 和 Throughput 在不同预算间差异不大，说明 decode 阶段的计算瓶颈主要在模型参数而非 KV cache 大小（对于 70M 小模型）。
- 该设置更适合展示 PyramidKV 在长上下文下的内存节省效果，而非 PPL 质量评估。

**2048/4096 长文本生成测试：**

- 在生成 4096 token 时，PyramidKV 20% 的 Attention FLOPs 从 77.309G 降至 36.063G，理论 attention 计算量降低约 53.4%。
- 同时 KV cache 从 48.0 MB 降至 9.6 MB，保持约 80% 的 KV cache 内存节省。
- 但 TPOT 从 4.38 ms/token 上升到 5.20 ms/token，Throughput 从 227.51 tok/s 降至 191.61 tok/s，说明在 `pythia-70m` 小模型上，理论 attention FLOPs 降低没有直接转化为端到端推理加速。

**总体结论：**

- PyramidKV 通过 layer-wise 金字塔预算分配，在几乎不损失生成质量的前提下显著降低了 KV cache 内存占用。
- 对于 `pythia-70m` 这类小模型，KV cache 压缩的内存收益在长上下文场景下更为明显。
- 当前实现的峰值显存受 `output_attentions=True` 影响偏高，实际部署中可通过更高效的 importance 估计方法（如 SnapKV 的 window attention）进一步优化。

## 7. 注意事项

- 首次运行会从 HuggingFace 下载模型和数据集，需要联网。
- `pg-19` 在新版 `datasets` 中旧式脚本不可直接使用；脚本会自动 fallback 到官方文件列表并下载 validation 文本。
- 如果 GPU 显存不足，可降低 `--input_length`、`--generate_length` 或 `--ppl_eval_tokens`。
