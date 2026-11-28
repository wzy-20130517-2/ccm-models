"""把自定义 checkpoint 转成 GPT-2 格式的 HF 模型，再转 GGUF。

为什么用 GPT-2 架构：
  llama.cpp 支持 gpt2，而 GPT-2 的结构和我们的完全一致：
    - 可学习位置嵌入 (wpe)      ← 我们也是
    - 融合 QKV (c_attn)          ← 我们也是
    - GELU 双线性 MLP (c_fc/c_proj) ← 我们也是
    - LayerNorm 带 bias          ← 我们也是
  所以权重能一一对应，不需要任何近似。

映射：
  tok.weight                   -> transformer.wte.weight
  pos.weight                   -> transformer.wpe.weight
  blocks.N.ln1                 -> transformer.h.N.ln_1
  blocks.N.attn.qkv            -> transformer.h.N.attn.c_attn
  blocks.N.attn.proj           -> transformer.h.N.attn.c_proj
  blocks.N.ln2                 -> transformer.h.N.ln_2
  blocks.N.mlp.0               -> transformer.h.N.mlp.c_fc
  blocks.N.mlp.2               -> transformer.h.N.mlp.c_proj
  ln_f                         -> transformer.ln_f
  head.weight                  -> lm_head.weight（和 wte 共享）

注意：GPT-2 从 c_attn 里拆 q/k/v 是按「前 D 列是 q，中间 D 列是 k，后 D 列是 v」，
和我们的 reshape(B,T,3,nh,hd) 顺序一致（q 全部 → k 全部 → v 全部）。
"""
import json
import os
import shutil

import torch

import sys
CKPT = sys.argv[1] if len(sys.argv) > 1 else '/data/data/com.termux/files/home/m80/base50_best.pt'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/data/com.termux/files/home/m80/gpt2'
TOK_SRC = '/data/data/com.termux/files/home/m80/tokenizer.json'


def main():
    ck = torch.load(CKPT, map_location='cpu')
    sd = ck['model']
    cfg = ck['config']
    V, D, L, H, C = (cfg['vocab'], cfg['dim'], cfg['layers'],
                     cfg['heads'], cfg['ctx'])
    print(f'源: V={V} D={D} L={L} H={H} ctx={C}')

    os.makedirs(OUT, exist_ok=True)
    out = {}
    out['transformer.wte.weight'] = sd['tok.weight']
    out['transformer.wpe.weight'] = sd['pos.weight']
    for i in range(L):
        s = f'blocks.{i}.'
        d = f'transformer.h.{i}.'
        out[d + 'ln_1.weight'] = sd[s + 'ln1.weight']
        out[d + 'ln_1.bias'] = sd[s + 'ln1.bias']
        # HF GPT-2 用 Conv1D，权重是 (in, out)，我们的是 (out, in)，要转置
        out[d + 'attn.c_attn.weight'] = sd[s + 'attn.qkv.weight'].t().contiguous()
        out[d + 'attn.c_proj.weight'] = sd[s + 'attn.proj.weight'].t().contiguous()
        # 我们的 qkv/proj 无 bias，但 llama.cpp 的 gpt2 架构要求存在。
        # 补全零，数学上等价于没有 bias。
        out[d + 'attn.c_attn.bias'] = torch.zeros(D * 3, dtype=torch.float16)
        out[d + 'attn.c_proj.bias'] = torch.zeros(D, dtype=torch.float16)
        out[d + 'ln_2.weight'] = sd[s + 'ln2.weight']
        out[d + 'ln_2.bias'] = sd[s + 'ln2.bias']
        out[d + 'mlp.c_fc.weight'] = sd[s + 'mlp.0.weight'].t().contiguous()
        out[d + 'mlp.c_fc.bias'] = sd[s + 'mlp.0.bias']
        out[d + 'mlp.c_proj.weight'] = sd[s + 'mlp.2.weight'].t().contiguous()
        out[d + 'mlp.c_proj.bias'] = sd[s + 'mlp.2.bias']
    out['transformer.ln_f.weight'] = sd['ln_f.weight']
    out['transformer.ln_f.bias'] = sd['ln_f.bias']
    out['lm_head.weight'] = sd['head.weight']

    # 转 fp16 省一半空间，转换脚本能吃
    out = {k: v.to(torch.float16) for k, v in out.items()}
    torch.save(out, os.path.join(OUT, 'pytorch_model.bin'))
    print(f'已写 pytorch_model.bin  {len(out)} 个张量')

    hf = {
        'architectures': ['GPT2LMHeadModel'],
        'model_type': 'gpt2',
        'vocab_size': V,
        'n_positions': C,
        'n_embd': D,
        'n_layer': L,
        'n_head': H,
        'n_inner': D * 4,
        'activation_function': 'gelu_new',
        'layer_norm_epsilon': 1e-5,
        'resid_pdrop': 0.0,
        'embd_pdrop': 0.0,
        'attn_pdrop': 0.0,
        'tie_word_embeddings': True,
        'torch_dtype': 'float16',
        'bos_token_id': 2,
        'eos_token_id': 1,
    }
    with open(os.path.join(OUT, 'config.json'), 'w') as f:
        json.dump(hf, f, indent=2)
    print('已写 config.json')

    shutil.copy(TOK_SRC, os.path.join(OUT, 'tokenizer.json'))
    print('已复制 tokenizer.json')

    tot = sum(v.numel() for v in out.values())
    print(f'总参数 {tot/1e6:.1f}M')


if __name__ == '__main__':
    main()
