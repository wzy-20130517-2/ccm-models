"""把 GSM8K 训练集转成 SFT 格式（text/q/gold）。

GSM8K 的 answer 里带 <<48/2=24>> 这种计算标注，去掉标注只留自然语言步骤。
参考解按行切，每行一步，拼进 <think>；#### 后面是最终答案。
"""
import json
import re

SRC = '/data/data/com.termux/files/home/ds/gsm8k_train-00000-of-00001.parquet'
OUT = '/data/data/com.termux/files/home/m80/gsm8k_sft.jsonl'

CALC = re.compile(r'<<[^>]*>>')


def main():
    import pyarrow.parquet as pq
    t = pq.read_table(SRC)
    rows = []
    for i in range(t.num_rows):
        q = t['question'][i].as_py().strip()
        a = t['answer'][i].as_py().strip()
        m = re.search(r'####\s*(-?[\d,\.]+)', a)
        if not m:
            continue
        gold = m.group(1).replace(',', '')
        body = a.split('####')[0]
        body = CALC.sub('', body).strip()
        steps = [ln.strip() for ln in body.split('\n') if ln.strip()]
        if not steps:
            continue
        think = ' '.join(steps)
        text = f'{q}\n<think>\n{think}\n</think>\n<answer>\n{gold}\n</answer>'
        rows.append({'text': text, 'q': q, 'gold': gold})
    with open(OUT, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'写出 {len(rows)} 条 -> {OUT}')
    print('--- 样例 ---')
    print(rows[0]['text'][:500])


if __name__ == '__main__':
    main()
