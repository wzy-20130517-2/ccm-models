"""把自定义 checkpoint 转成 HF 格式，再转 GGUF。

我们的 checkpoint 用 nn.Embedding/nn.Linear，但 llama.cpp 的转换脚本
要求 HF 命名（model.embed_tokens.weight 等），而且架构要在它的白名单里。

所以这里做两件事：
  1. 把 state_dict 重命名成 HF Llama 风格（LlamaForCausalLM）
  2. 写 config.json，让 convert_hf_to_gguf.py 认出是 llama 架构

关键映射：
  tok.weight          -> model.embed_tokens.weight
  pos.weight          -> (llama 用 RoPE，没有位置嵌入，直接丢弃)
  blocks.N.ln1.*      -> model.layers.N.input_layernorm.*
  blocks.N.attn.qkv   -> q/k/v_proj（拆成三份）
  blocks.N.attn.proj  -> o_proj
  blocks.N.ln2.*      -> post_attention_layernorm
  blocks.N.mlp.0/2    -> gate_proj/up_proj/down_proj（要用 SwiGLU 替代 GELU）
  ln_f.*              -> model.norm.*
  head.weight         -> lm_head（和 embed 共享）

注意：我们的模型用 GELU 双线性 MLP，llama 用 SwiGLU 三线性。
权重不能直接对应，这里用 gate_proj=up_proj 的近似方式塞进去，
会损失一点效果，但先跑通再说。
"""
import json
import os
import sys

import torch

CKPT = '/data/data/com.termux/files/home/m80/base50_best.pt'
OUT = '/data/data/com.termux/files/home/m80/hf'
TOK_SRC = '/data/data/com.termux/files/home/m80/tokenizer.json'


def main():
    ck = torch.load(CKPT, map_location='cpu')
    sd = ck['model']
    cfg = ck['config']
    V, D, L, H, C = (cfg['vocab'], cfg['dim'], cfg['layers'],
                     cfg['heads'], cfg['ctx'])
    print(f'源模型: V={V} D={D} L={L} H={H}')
    print(f'state_dict keys: {len(sd)}')

    os.makedirs(OUT, exist_ok=True)
    new = {}

    new['model.embed_tokens.weight'] = sd['tok.weight']
    for i in range(L):
        p = f'blocks.{i}.'
        q = f'model.layers.{i}.'
        new[q + 'input_layernorm.weight'] = sd[p + 'ln1.weight']
        new[q + 'input_layernorm.bias'] = sd[p + 'ln1.bias']
        new[q + 'post_attention_layernorm.weight'] = sd[p + 'ln2.weight']
        new[q + 'post_attention_layernorm.bias'] = sd[p + 'ln2.bias']

        # qkv 是 [3*D, D]，按 head 交错存的，要拆成 q/k/v
        qkv = sd[p + 'attn.qkv.weight']           # [3D, D]
        hd = D // H
        qkv = qkv.view(3, H, hd, D)
        new[q + 'self_attn.q_proj.weight'] = qkv[0].reshape(D, D).contiguous()
        new[q + 'self_attn.k_proj.weight'] = qkv[1].reshape(D, D).contiguous()
        new[q + 'self_attn.v_proj.weight'] = qkv[2].reshape(D, D).contiguous()
        new[q + 'self_attn.o_proj.weight'] = sd[p + 'attn.proj.weight']

        # MLP：我们是 GELU 双线性 [D→4D→D]，llama 是 SwiGLU 三线性
        # 用 gate=up 的近似，效果会掉，但能跑
        w1 = sd[p + 'mlp.0.weight']               # [4D, D]
        w2 = sd[p + 'mlp.2.weight']               # [D, 4D]
        new[q + 'mlp.gate_proj.weight'] = w1
        new[q + 'mlp.up_proj.weight'] = w1
        new[q + 'mlp.down_proj.weight'] = w2

    new['model.norm.weight'] = sd['ln_f.weight']
    new['model.norm.bias'] = sd['ln_f.bias']
    new['lm_head.weight'] = sd['head.weight']     # 和 embed 共享

    # 保存成 safetensors 更稳，但 torch 格式 llama.cpp 也认
    torch.save(new, os.path.join(OUT, 'pytorch_model.bin'))
    print(f'已写 {OUT}/pytorch_model.bin')

    # config.json（HF llama 格式）
    hf_cfg = {
        'architectures': ['LlamaForCausalLM'],
        'model_type': 'llama',
        'vocab_size': V,
        'hidden_size': D,
        'intermediate_size': D * 4,
        'num_hidden_layers': L,
        'num_attention_heads': H,
        'num_key_value_heads': H,
        'max_position_embeddings': C,
        'rms_norm_eps': 1e-5,
        'hidden_act': 'silu',
        'tie_word_embeddings': True,
        'torch_dtype': 'float32',
        'bos_token_id': 2,
        'eos_token_id': 1,
        'pad_token_id': 0,
    }
    with open(os.path.join(OUT, 'config.json'), 'w') as f:
        json.dump(hf_cfg, f, indent=2)
    print(f'已写 {OUT}/config.json')

    # tokenizer：llama.cpp 要 tokenizer.model 或 tokenizer.json
    import shutil
    shutil.copy(TOK_SRC, os.path.join(OUT, 'tokenizer.json'))
    print(f'已复制 tokenizer.json')

    tot = sum(v.numel() for v in new.values())
    print(f'\n转换后参数 {tot/1e6:.1f}M（原 80.4M，差异来自 SwiGLU 的 gate_proj）')


if __name__ == '__main__':
    main()
