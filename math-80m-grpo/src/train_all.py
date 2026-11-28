"""80M base → 上下文扩容 → SFT(<think>/<answer>) → GRPO

三个阶段串成一次 kernel 跑完，中途权重存 /kaggle/working。

=== 阶段 0：上下文扩容 512 → 1024 ===
pos 嵌入是可学习的 (512, 640)。扩到 (1024, 640)：
  前 512 行原样继承，后 512 行用「前 512 行的均值 + 小噪声」初始化
  （比纯随机收敛快得多，纯随机要几百步才能把新位置拉回正常尺度）。
然后小 lr 续训 300 步，只让新位置适应，不破坏原有权重。

=== 阶段 1：SFT ===
数据 9772 条，格式：
  题干\n<think>\n推理\n</think>\n<answer>\n答案\n</answer>
只对 <answer> 之后的 token 算 loss 权重更高是常见做法，但这里模型太小，
全程算 loss 更稳（数据量小，不需要精挑）。loss mask 掉题干部分。

=== 阶段 2：GRPO ===
R1-Zero 的做法，但用 SFT 后的模型（R1 路线而非 Zero）。
  G=8 组采样，组内标准化算 advantage
  奖励 = 准确率(0/1) + 格式(0.1)
  lr 1e-6，clip 0.2，KL 0.001

启动：python3 train_all.py
双卡自动 spawn。
"""
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# ---------------- 配置 ----------------
DIM, LAYERS, HEADS = 640, 12, 10
VOCAB = 32768
CTX_OLD, CTX = 512, 1024          # 扩容目标

BASE_CKPT = '/kaggle/input/notebooks/wzy20130517/refl-base-80m/base50_best.pt'
TOK_PATH = '/kaggle/input/notebooks/wzy20130517/refl-base-80m/tokenizer.json'
SFT_DATA = '/kaggle/input/notebooks/wzy20130517/refl-sft-data/sft_fmt.jsonl'
RL_DATA = '/kaggle/input/notebooks/wzy20130517/refl-sft-data/rl_train.jsonl'
OUT = '/kaggle/working'

# 阶段 0
EXPAND_STEPS = 300
EXPAND_LR = 1e-4
EXPAND_BATCH = 8
EXPAND_ACCUM = 4

# 阶段 1
SFT_EPOCHS = 3
SFT_LR = 5e-5
SFT_BATCH = 8
SFT_ACCUM = 4
SFT_MAXLEN = 768

# 阶段 2
RL_STEPS = 1500
RL_LR = 1e-6
RL_GROUP = 8
RL_CLIP = 0.2
RL_KL = 0.001
RL_MAXLEN = 512
RL_TEMP = 1.0
RL_TOP_P = 0.95
RL_MAXPROMPT = 200

CLIP = 1.0
LOG_EVERY = 20


# ---------------- 模型 ----------------
class Attn(nn.Module):
    def __init__(self, dim, nh):
        super().__init__()
        self.nh, self.hd = nh, dim // nh
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache=None, past=0):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.nh, self.hd)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        if cache is not None:
            ck, cv = cache
            if ck is not None:
                k = torch.cat([ck, k], dim=2)
                v = torch.cat([cv, v], dim=2)
        new_cache = (k, v)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        if T > 1 or past > 0:
            mask = torch.full((T, k.shape[2]), float('-inf'),
                              device=x.device, dtype=x.dtype)
            for i in range(T):
                mask[i, :past + i + 1] = 0
            a = a + mask
        out = (F.softmax(a, -1) @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out), new_cache


class Blk(nn.Module):
    def __init__(self, dim, nh):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attn(dim, nh)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, x, cache=None, past=0):
        h, nc = self.attn(self.ln1(x), cache, past)
        x = x + h
        return x + self.mlp(self.ln2(x)), nc


class BaseLM(nn.Module):
    def __init__(self, vocab, dim=DIM, layers=LAYERS, heads=HEADS, ctx=CTX):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(ctx, dim)
        self.blocks = nn.ModuleList([Blk(dim, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.ctx = ctx
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, caches=None, past=0):
        T = idx.shape[1]
        h = self.tok(idx) + self.pos(torch.arange(past, past + T,
                                                   device=idx.device))
        new_caches = [] if caches is not None else None
        for i, b in enumerate(self.blocks):
            c = caches[i] if caches is not None else None
            h, nc = b(h, c, past)
            if new_caches is not None:
                new_caches.append(nc)
        logits = self.head(self.ln_f(h))
        return (logits, new_caches) if caches is not None else logits

    @torch.no_grad()
    def generate(self, idx, max_new, temp=1.0, top_p=0.95, eos=1):
        """贪心/采样生成，带 KV cache。返回 (新 token 列表, 是否遇 eos)"""
        self.eval()
        caches = [None] * len(self.blocks)
        past = 0
        out = []
        cur = idx
        for _ in range(max_new):
            logits, caches = self(cur, caches, past)
            past += cur.shape[1]
            lg = logits[0, -1] / max(temp, 1e-6)
            if top_p < 1.0:
                srt, sidx = torch.sort(lg, descending=True)
                cum = torch.cumsum(F.softmax(srt, -1), -1)
                cut = int((cum > top_p).nonzero()[0]) + 1 if (cum > top_p).any() \
                    else srt.numel()
                keep = sidx[:cut]
                probs = F.softmax(srt[:cut], -1)
                pick = torch.multinomial(probs, 1)
                nxt = keep[pick]
            else:
                nxt = torch.multinomial(F.softmax(lg, -1), 1)
            tok = int(nxt.item())
            out.append(tok)
            if tok == eos:
                return out, True
            cur = nxt.view(1, 1)
        return out, False


def chunked_ce(logits, y, V, chunks=4):
    bs = logits.shape[0]
    ch = max(1, bs // chunks)
    total = 0.0
    for i in range(0, bs, ch):
        total = total + F.cross_entropy(
            logits[i:i + ch].reshape(-1, V), y[i:i + ch].reshape(-1),
            reduction='sum')
    return total / (bs * logits.shape[1])


# ---------------- 训练辅助 ----------------
def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def save(obj, name):
    if is_main():
        p = os.path.join(OUT, name)
        torch.save(obj, p)
        log(f'  [存] {name}')


# ---------------- 阶段 0：扩容 ----------------
def expand_pos(model, old_ctx, new_ctx):
    old_w = model.pos.weight.data
    dim = old_w.shape[1]
    mean = old_w.mean(dim=0, keepdim=True)
    std = old_w.std().item() * 0.1
    new_w = torch.empty(new_ctx, dim, device=old_w.device, dtype=old_w.dtype)
    new_w[:old_ctx] = old_w
    new_w[old_ctx:] = mean + torch.randn(new_ctx - old_ctx, dim,
                                         device=old_w.device) * std
    model.pos = nn.Embedding(new_ctx, dim).to(old_w.device)
    model.pos.weight.data = new_w
    model.ctx = new_ctx
    return model


def load_tokenizer(tok_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    return tok


def build_encoder(tok):
    """返回 (encode_fn, pad_id)"""
    vocab = tok.get_vocab()
    pad_id = vocab.get('<pad>', 0)
    eos_id = vocab.get('<eos>', 1)

    def enc(s):
        return tok.encode(s).ids

    return enc, pad_id, eos_id


# ---------------- 阶段 1：SFT ----------------
def sft_batch(rows, enc, pad_id, maxlen, ctx, device):
    """把若干条 text 拼成定长 batch，返回 (x, y, mask)"""
    maxlen = min(maxlen, ctx)
    xs, ys, ms = [], [], []
    for r in rows:
        ids = enc(r['text'])[:maxlen]
        # 只 mask 掉题干，从 <think> 开始算 loss —— 推理过程也要学，
        # 否则模型只会吐答案，学不到怎么推。
        think_ids = enc('<think>')
        cut = 0
        for i in range(len(ids) - len(think_ids)):
            if ids[i:i + len(think_ids)] == think_ids:
                cut = i
                break
        x = ids[:-1]
        y = ids[1:]
        m = [0] * len(x)
        for i in range(max(cut - 1, 0), len(m)):
            m[i] = 1
        # pad
        padn = ctx - len(x)
        x = x + [pad_id] * padn
        y = y + [pad_id] * padn
        m = m + [0] * padn
        xs.append(x[:ctx])
        ys.append(y[:ctx])
        ms.append(m[:ctx])
    return (torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
            torch.tensor(ms, dtype=torch.float, device=device))


# ---------------- 阶段 2：GRPO ----------------
ANS_RE = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.S)


def extract_answer(text):
    m = ANS_RE.search(text)
    if not m:
        return None
    return m.group(1).strip()


def norm_num(s):
    if s is None:
        return None
    s = s.strip()
    m = re.search(r'-?\d+(?:\.\d+)?', s)
    if not m:
        return None
    v = m.group(0)
    try:
        f = float(v)
        return f
    except ValueError:
        return None


def reward_of(text, gold):
    """R1 风格：准确率 + 格式"""
    pred = extract_answer(text)
    fmt = 1.0 if pred is not None else 0.0
    if pred is None:
        return 0.0
    pv, gv = norm_num(pred), norm_num(gold)
    acc = 1.0 if (pv is not None and gv is not None
                  and abs(pv - gv) < 1e-6) else 0.0
    return acc + 0.1 * fmt


def build_prompt(q, enc):
    return enc(q + '\n<think>\n')


def main_worker(rank, world):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29501'
    dist.init_process_group('nccl', rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    t0 = time.time()
    log('=' * 60)
    log(f'  world={world}  ' + '  '.join(
        torch.cuda.get_device_name(i) for i in range(world)))
    log('=' * 60)

    # ---- 载入 base ----
    ck = torch.load(BASE_CKPT, map_location='cpu')
    cfg = ck['config']
    model = BaseLM(cfg['vocab'], cfg['dim'], cfg['layers'],
                   cfg['heads'], CTX_OLD)
    model.load_state_dict(ck['model'])
    log(f'base 载入: {model.n_params()/1e6:.1f}M  val={ck.get("val")}')
    tok = load_tokenizer(TOK_PATH)
    enc, pad_id, eos_id = build_encoder(tok)

    # ---- 阶段 0：扩容 ----
    log('\n[阶段 0] 位置嵌入 512 → 1024')
    model = expand_pos(model, CTX_OLD, CTX).to(device)
    sft_rows = [json.loads(l) for l in open(SFT_DATA, encoding='utf-8')]
    log(f'  数据 {len(sft_rows)} 条')

    ddp = DDP(model, device_ids=[rank], find_unused_parameters=False)
    opt = torch.optim.AdamW(model.parameters(), lr=EXPAND_LR,
                            weight_decay=0.1, betas=(0.9, 0.95))
    rng = np.random.default_rng(rank)
    model.train()
    for step in range(EXPAND_STEPS):
        opt.zero_grad(set_to_none=True)
        for _ in range(EXPAND_ACCUM):
            idxs = rng.integers(0, len(sft_rows), EXPAND_BATCH)
            rows = [sft_rows[i] for i in idxs]
            x, y, m = sft_batch(rows, enc, pad_id, 768, CTX, device)
            logits = model(x)
            loss = chunked_ce(logits, y, cfg['vocab']) / EXPAND_ACCUM
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        if step % LOG_EVERY == 0:
            log(f'  step {step}/{EXPAND_STEPS}  loss {loss.item():.4f}')
    save({'model': model.state_dict(), 'config': {**cfg, 'ctx': CTX}},
         's0_expand.pt')
    log(f'  阶段0 完成，用时 {(time.time()-t0)/60:.1f} 分钟')

    # ---- 阶段 1：SFT ----
    log('\n[阶段 1] SFT  <think>/<answer>')
    t1 = time.time()
    per_epoch = max(len(sft_rows) // (SFT_BATCH * SFT_ACCUM * world), 1)
    total_steps = per_epoch * SFT_EPOCHS
    warm = max(int(total_steps * 0.03), 1)
    log(f'  {len(sft_rows)} 条 × {SFT_EPOCHS} epoch = {total_steps} 步'
        f'  (有效 batch {SFT_BATCH*SFT_ACCUM*world})')

    def lr_at(s):
        if s < warm:
            return SFT_LR * (s + 1) / warm
        p = (s - warm) / max(total_steps - warm, 1)
        return SFT_LR * 0.5 * (1 + math.cos(math.pi * p))

    opt = torch.optim.AdamW(model.parameters(), lr=SFT_LR,
                            weight_decay=0.1, betas=(0.9, 0.95))
    step = 0
    for ep in range(SFT_EPOCHS):
        order = rng.permutation(len(sft_rows))
        for i in range(per_epoch):
            batch_ids = order[i * SFT_BATCH * SFT_ACCUM:
                              (i + 1) * SFT_BATCH * SFT_ACCUM]
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for j in range(SFT_ACCUM):
                chunk = batch_ids[j * SFT_BATCH:(j + 1) * SFT_BATCH]
                rows = [sft_rows[k] for k in chunk]
                x, y, m = sft_batch(rows, enc, pad_id, SFT_MAXLEN, CTX, device)
                logits = model(x)
                # 只对 mask=1 的位置算 loss（答案部分）
                lf = F.cross_entropy(logits.reshape(-1, cfg['vocab']),
                                     y.reshape(-1), reduction='none')
                lf = lf.view(y.shape)
                loss = (lf * m).sum() / m.sum().clamp(min=1) / SFT_ACCUM
                loss.backward()
                tot += loss.item()
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            step += 1
            if step % LOG_EVERY == 0:
                log(f'  step {step}/{total_steps}  loss {tot:.4f}'
                    f'  lr {lr_at(step):.2e}')
    save({'model': model.state_dict(), 'config': {**cfg, 'ctx': CTX}},
         's1_sft.pt')
    log(f'  阶段1 完成，用时 {(time.time()-t1)/60:.1f} 分钟')

    # ---- 阶段 2：GRPO ----
    log('\n[阶段 2] GRPO  G=%d' % RL_GROUP)
    t2 = time.time()
    rl_rows = [json.loads(l) for l in open(RL_DATA, encoding='utf-8')]
    log(f'  数据 {len(rl_rows)} 条')

    # 冻结一份参考模型算 KL
    ref = BaseLM(cfg['vocab'], cfg['dim'], cfg['layers'],
                 cfg['heads'], CTX)
    ref.load_state_dict(model.state_dict())
    ref.to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=RL_LR,
                            weight_decay=0.0, betas=(0.9, 0.95))
    model.train()
    stat_acc, stat_fmt = [], []

    for step in range(RL_STEPS):
        ridx = int(rng.integers(0, len(rl_rows)))
        row = rl_rows[ridx]
        prompt_ids = build_prompt(row['q'], enc)[:RL_MAXPROMPT]
        p = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        # 采样 G 次
        samples = []
        with torch.no_grad():
            for g in range(RL_GROUP):
                ids, hit_eos = model.generate(
                    p, RL_MAXLEN, temp=RL_TEMP, top_p=RL_TOP_P, eos=eos_id)
                txt = tok.decode(ids)
                r = reward_of(txt, row['gold'])
                samples.append((ids, r, txt))
        rewards = [s[1] for s in samples]
        mean_r = sum(rewards) / len(rewards)
        std_r = (sum((x - mean_r) ** 2 for x in rewards) / len(rewards)) ** 0.5
        stat_acc.append(sum(1 for s in samples
                            if extract_answer(s[2]) is not None
                            and norm_num(extract_answer(s[2])) is not None
                            and abs(norm_num(extract_answer(s[2]))
                                    - norm_num(row['gold'])) < 1e-6))
        stat_fmt.append(sum(1 for s in samples if extract_answer(s[2])))

        if std_r < 1e-8:
            # 组内全同，没有梯度信号
            if step % LOG_EVERY == 0:
                log(f'  step {step}/{RL_STEPS}  advantage 全零，跳过'
                    f'  (r={rewards[0]:.2f})')
            continue

        # 算 logprob 并反传
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        n_used = 0
        for ids, r, txt in samples:
            adv = (r - mean_r) / (std_r + 1e-8)
            if abs(adv) < 1e-6:
                continue
            full = torch.tensor([prompt_ids + ids], dtype=torch.long,
                                device=device)
            lp_in = full[:, :-1]
            tgt = full[:, 1:]
            logits = model(lp_in)
            lp = F.log_softmax(logits[:, -len(ids):].float(), -1)
            tgt_t = tgt[:, -len(ids):]
            tok_lp = lp.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
            # KL 到参考模型
            with torch.no_grad():
                rlogits = ref(lp_in)
                rlp = F.log_softmax(rlogits[:, -len(ids):].float(), -1)
                rlp_t = rlp.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
            kl = (tok_lp - rlp_t).mean()
            obj = -(adv * tok_lp.mean()) + RL_KL * kl
            (obj / RL_GROUP).backward()
            loss_acc += obj.item()
            n_used += 1
        if n_used:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
        if step % LOG_EVERY == 0:
            a = sum(stat_acc[-LOG_EVERY:]) / max(
                len(stat_acc[-LOG_EVERY:]) * RL_GROUP, 1)
            f = sum(stat_fmt[-LOG_EVERY:]) / max(
                len(stat_fmt[-LOG_EVERY:]) * RL_GROUP, 1)
            log(f'  step {step}/{RL_STEPS}  R={mean_r:.2f}  '
                f'acc={a*100:.0f}%  fmt={f*100:.0f}%  '
                f'loss={loss_acc/max(n_used,1):.3f}')

        if step > 0 and step % 300 == 0:
            save({'model': model.state_dict(), 'config': {**cfg, 'ctx': CTX}},
                 f's2_grpo_{step}.pt')

    save({'model': model.state_dict(), 'config': {**cfg, 'ctx': CTX}},
         's2_grpo_final.pt')
    log(f'  阶段2 完成，用时 {(time.time()-t2)/60:.1f} 分钟')
    log(f'\n全部完成，总用时 {(time.time()-t0)/60:.1f} 分钟')
    dist.destroy_process_group()


def main():
    n = torch.cuda.device_count()
    if n >= 2 and os.environ.get('WORLD_SIZE') is None:
        import torch.multiprocessing as mp
        mp.spawn(main_worker, nprocs=n, args=(n,), join=True)
    else:
        main_worker(0, 1)


if __name__ == '__main__':
    main()
