# ccm-models

在一台 Android 手机（Termux）上从零训练 / 微调出来的小语言模型权重与配套源码。

三个模型互相独立，来源、架构、训练方式都不同，不要当成同一个系列。

## 目录

| 目录 | 模型 | 参数 | 架构 | 体积 |
|---|---|---|---|---|
| `jay-768/` | 周杰伦人格 SFT（MiniMind 768） | 63.91M | MiniMind（RMSNorm + RoPE + GQA，tie embeddings） | 权重 127MB + GGUF 128MB |
| `jay512/` | 同上，512 隐藏维小版 | 约 30M | 同上 | 权重 60MB + GGUF 60MB |
| `math-80m-grpo/` | 小学数学推理（GRPO 第二阶段） | 约 80M | GPT-2（640d / 12 层 / 10 头） | 权重 203MB + GGUF 206MB |

**所有超过 GitHub 单文件 100MB 上限的权重都已用 `split -b 70M` 切成 `.part-NN` 分包。**
下载后进对应目录执行：

```bash
bash scripts/merge-parts.sh jay-768
bash scripts/merge-parts.sh math-80m-grpo/hf
```

---

## jay-768 / jay512

周杰伦语料上的对话微调模型。基座是 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的实现，
训练、数据清洗、导出 GGUF 全部在 Termux 里本地完成。

**架构**（`jay-768/config.json`）：

| 项 | 值 |
|---|---|
| hidden_size | 768 |
| num_hidden_layers | 8 |
| num_attention_heads | 8（KV 头 4，GQA） |
| intermediate_size | 2432 |
| vocab_size | 6400 |
| max_position_embeddings | 32768（RoPE theta 1e6） |
| tie_word_embeddings | true |
| 参数量 | 63.91M |

**训练数据**：`sft_jay.jsonl` 1400 条 + `sft_jay_v2.jsonl` 1486 条（周杰伦访谈 / 歌词 / 人格问答，
`conversations` 字段的 user/assistant 对），另有 `bench40.jsonl` 40 条自建评测集。

**训练配置**（`logs/train.log`）：1 epoch / 700 step，AdamW，lr 1e-5 余弦衰减，
loss 从 3.53 降到 2.38 附近。单步约 90～124 分钟——这是在手机上跑的量级。

**实际效果**（`logs/infer.log` 原样摘录，未做美化）：

```
问：你平时都听什么音乐？
答：钢琴、吉他，还有自然界的声音。

问：最近在忙什么？
答：我刚出道的时候，挺佩服他的骄傲。
```

回答有短句人设感，但存在明显幻觉和逻辑断裂。63M 参数 + 1400 条数据就是这个水平，不要期待对话可用性。

**使用**：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("jay-768")
model = AutoModelForCausalLM.from_pretrained("jay-768")

msgs = [{"role": "user", "content": "你平时都听什么音乐？"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=64, do_sample=True, temperature=0.7)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

`jay-768/chat_template.jinja` 是训练时用的模板，推理必须一致。

GGUF 版可直接 `llama-cli -m jay-f16.gguf`（Merge 分包后）。

---

## math-80m-grpo

**和 MiniMind 无关**，是独立从零写的 GPT-2 实现 + 自建词表 + 三阶段训练流水线。

**架构**（`math-80m-grpo/hf/config.json`）：

| 项 | 值 |
|---|---|
| model_type | gpt2 |
| n_embd | 640 |
| n_layer | 12 |
| n_head | 10 |
| n_inner | 2560 |
| vocab_size | 32768 |
| n_positions | 1024 |
| activation | gelu_new |
| tie_word_embeddings | true |

**训练阶段**：

1. `base` —— 在混合数学语料上预训练（`sft_train.jsonl` 约 10 万条、
   `rl_train.jsonl` / `rl_split.jsonl` 为 RL 阶段的数据划分）
2. `sft` —— 格式化 SFT，让模型学会 `<answer>...</answer>` 的输出结构
3. `grpo` —— 本仓库权重。组相对策略优化，自定义 reward（答案正确 +1.0，
   格式合规 +0.1，所以日志里最好样本 `r=1.10`、最差 `r=0.00`）

`src/train_all.py` 是完整训练脚本（含 GRPO 的 advantage 计算与 generate 循环），
另外还有 `make_sft.py` / `make_gsm8k_sft.py`（数据构造）、`to_gpt2.py` / `to_hf.py`（格式转换）、
`gsm8k_test.py`（评测）。

**训练日志原文片段**（`full.log`，step 530/2200）：

```
[题] 小明有10块糖，如果他想和朋友们分享，每人可以分得2块糖，那么他最多能和几个朋友分享？
[真] 5
[最好 r=1.10] 小明有10块糖，他要和朋友们分享，每人可以分得2块糖，那么小明最多能和多少个朋友分享呢？...
```

模型确实学会了先复述题意、再算、最后 `<answer>` 输出。**但准确率没跑出可靠数字**——
`gsm8k_test.json` 题库在仓库里，`local_eval.py` / `gsm8k_test.py` 可直接跑，自己测。

**使用**：

```bash
# GGUF（Merge 分包后）
llama-cli -m math80m-grpo.gguf -p "小明有5个苹果，拿走2个，还剩几个？" -n 256

# HF
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained('math-80m-grpo/hf')
m = AutoModelForCausalLM.from_pretrained('math-80m-grpo/hf')
ids = tok('小明有5个苹果，拿走2个，还剩几个？', return_tensors='pt').input_ids
print(tok.decode(m.generate(ids, max_new_tokens=200)[0], skip_special_tokens=True))
"
```

---

## 环境

全部在一台 Redmi Note 15 Pro（天玑 7400-Ultra，8 核，纯 CPU）的 Termux + proot Debian 里完成。
训练走 PyTorch CPU，128MB 权重的 jay-768 单 epoch 700 步跑了约一天。
GRPO 阶段用了 Kaggle 免费 GPU 配额（脚本在 `math-80m-grpo/src/`，改成 Kaggle kernel 即可复用）。

## 声明

权重是实验产物，仅供研究参考，不保证任何实际用途下的表现。
jay 系列使用周杰伦的公开访谈 / 歌词作为训练素材，模型输出中的"人格"完全由数据拟合而来，
**不代表周杰伦本人的任何真实观点**，请勿将模型输出当作其本人言论传播。