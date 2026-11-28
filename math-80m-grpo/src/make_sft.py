"""把 RL 数据转成 SFT 格式（<think>/<answer>）。

源: rl_train.jsonl  {"q": 题干, "gold": 标准答案}
需要再读一遍原始 output 拿推理文本 —— 但 rl_train.jsonl 里没存。

所以这个脚本重新拉数据集，按 q 匹配 rl_train 的 gold，
生成 sft_fmt.jsonl {"text": "<完整训练样本>"}

格式（对齐 R1）：
  题目\n<think>\n推理\n</think>\n<answer>\nN\n</answer>

推理部分 = 原 output 去掉含「答案」的末句（避免答案在 think 里重复）。
"""
import json
import re

from datasets import load_dataset

RL = '/data/data/com.termux/files/home/m80/rl_train.jsonl'
OUT = '/data/data/com.termux/files/home/m80/sft_fmt.jsonl'


def main():
    # 读 gold
    gold = {}
    for line in open(RL, encoding='utf-8'):
        d = json.loads(line)
        gold[d['q']] = d['gold']
    print(f'目标 {len(gold)} 条')

    ds = load_dataset('BelleGroup/school_math_0.25M', split='train',
                      streaming=True)
    n = 0
    skipped = {}
    f = open(OUT, 'w', encoding='utf-8')
    for d in ds:
        q = str(d.get('instruction', '')).strip()
        if q not in gold:
            continue
        a = str(d.get('output', '')).strip()
        # 去掉含「答案」的行，剩下的就是纯推理
        lines = [x.strip() for x in a.split('\n') if x.strip()]
        think = [x for x in lines if '答案' not in x]
        if not think:
            continue
        body = '\n'.join(think)

        # 一致性检查：推理里最后出现的 "= N" 必须等于 gold，
        # 否则说明抽取的答案和推理矛盾（例如算出差额却写了原数），丢掉。
        eqs = re.findall(r'=\s*(-?\d+(?:\.\d+)?)\s*(?:元|个|支|本|块|颗|张|只|米|厘米)?',
                         body)
        if eqs:
            last = eqs[-1]
            g = gold[q]
            try:
                if abs(float(last) - float(g)) > 1e-6:
                    skipped['矛盾'] = skipped.get('矛盾', 0) + 1
                    continue
            except ValueError:
                pass

        text = (f'{q}\n'
                f'<think>\n{body}\n</think>\n'
                f'<answer>\n{gold[q]}\n</answer>')
        f.write(json.dumps({'text': text, 'q': q, 'gold': gold[q]},
                           ensure_ascii=False) + '\n')
        n += 1
        if n % 2000 == 0:
            print(f'  {n}…', flush=True)
    f.close()
    print(f'生成 {n} 条 → {OUT}')
    if skipped:
        print('跳过原因:', skipped)


if __name__ == '__main__':
    main()
