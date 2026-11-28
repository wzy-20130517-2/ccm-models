"""用 GSM8K 测试集评模型。

GSM8K 每题格式：
  question: "Natalia sold clips to 48 of her friends..."
  answer:   "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n...\n#### 72"

最后一行 `#### N` 是标准答案。

判分：
  从模型输出里抽 <answer> 内容；抽不到就抽最后一个数字。
  和标准答案比对。

用法：
  python3 gsm8k_test.py <model.gguf> [题目数]
  默认跑全部 1319 题。
"""
import json
import re
import subprocess
import sys
import time

import pyarrow.parquet as pq

GSM8K = '/data/data/com.termux/files/home/ds/gsm8k_test-00000-of-00001.parquet'
PORT = 8085
ANS_RE = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.S)


def load_gsm8k(n=None):
    t = pq.read_table(GSM8K)
    rows = []
    for i in range(t.num_rows):
        q = t['question'][i].as_py()
        a = t['answer'][i].as_py()
        m = re.search(r'####\s*(-?[\d,\.]+)', a)
        if not m:
            continue
        gold = m.group(1).replace(',', '')
        rows.append((q, gold))
        if n and len(rows) >= n:
            break
    return rows


def norm(s):
    if s is None:
        return None
    nums = re.findall(r'-?\d+(?:\.\d+)?', str(s).replace(',', ''))
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def ask(prompt, max_new=400):
    body = json.dumps({
        'prompt': prompt, 'n_predict': max_new,
        'temperature': 0.0, 'top_p': 1.0,
    })
    r = subprocess.run(
        ['curl', '-s', '-m', '90', f'http://127.0.0.1:{PORT}/completion',
         '-H', 'Content-Type: application/json', '-d', body],
        capture_output=True, text=True)
    try:
        return json.loads(r.stdout)['content']
    except Exception:
        return ''


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    gguf = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None

    print(f'模型: {gguf}')
    print('启动 server…', flush=True)
    proc = subprocess.Popen(
        ['llama-server', '-m', gguf, '--port', str(PORT), '-t', '4',
         '-c', '2048', '--no-webui'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # 等就绪
    for _ in range(40):
        time.sleep(1)
        r = subprocess.run(
            ['curl', '-s', '-m', '2',
             f'http://127.0.0.1:{PORT}/health'], capture_output=True,
            text=True)
        if 'ok' in r.stdout:
            break
    else:
        print('server 起不来')
        proc.kill()
        return

    rows = load_gsm8k(limit)
    print(f'题目 {len(rows)} 道\n', flush=True)

    ok = 0
    t0 = time.time()
    for i, (q, gold) in enumerate(rows):
        prompt = q + '\n'
        out = ask(prompt)
        m = ANS_RE.search(out)
        pred = m.group(1) if m else out
        pv, gv = norm(pred), norm(gold)
        hit = pv is not None and gv is not None and abs(pv - gv) < 1e-6
        if hit:
            ok += 1
        if (i + 1) % 10 == 0:
            acc = ok / (i + 1) * 100
            el = time.time() - t0
            print(f'  {i+1}/{len(rows)}  acc={acc:.1f}%  '
                  f'已用 {el/60:.1f} 分钟', flush=True)
        if i < 3:
            print(f'    [题] {q[:70]}')
            print(f'    [真] {gold}')
            print(f'    [出] {out[:90].replace(chr(10), " ")}', flush=True)

    print(f'\n最终: {ok}/{len(rows)} = {ok/len(rows)*100:.1f}%')
    proc.kill()


if __name__ == '__main__':
    main()
