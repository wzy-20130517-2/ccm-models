#!/usr/bin/env bash
# 把仓库里的 *.part-NN 切包还原成原始文件。
# 用法：bash scripts/merge-parts.sh <模型目录>
set -euo pipefail

dir="${1:-.}"
cd "$dir"

shopt -s nullglob
for first in *.part-00; do
    base="${first%.part-00}"
    echo "合并 $base ..."
    parts=("$base".part-*)
    cat "${parts[@]}" > "$base"
    rm -f "${parts[@]}"
    echo "  -> $base ($(stat -c%s "$base") 字节)"
done

echo "完成。"