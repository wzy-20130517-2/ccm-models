#!/usr/bin/env bash
# 逐个文件用 gh api 上传到 ccm-models 仓库。
# 关键：base64 内容先落盘，用 -F content=@file 传，不能走命令行参数（94MB 会超出 ARG_MAX 卡死）。
set -uo pipefail
cd "$(dirname "$0")"

REPO="wzy-20130517-2/ccm-models"
BASE="repos/$REPO/contents"
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT

get_sha() {
    gh api "$BASE/$1" --jq '.sha' 2>/dev/null || true
}

upload() {
    local f="$1" sha
    sha=$(get_sha "$f")
    base64 -w0 "$f" > "$TMP"
    local args=(-X PUT "$BASE/$f" -f message="添加 $f" -F "content=@$TMP")
    [[ -n "$sha" ]] && args+=(-f sha="$sha")
    if gh api "${args[@]}" --jq '.commit.sha' >/dev/null 2>&1; then
        echo "OK   $f"
        return 0
    fi
    echo "FAIL $f"
    return 1
}

# 跳过已上传的文件
DONE="README.md jay-768/chat_template.jinja jay-768/config.json jay-768/generation_config.json scripts/merge-parts.sh"

for f in $(find . -type f -not -path "./.git/*" -not -name "upload.sh" | sed 's|^\./||' | sort); do
    case " $DONE " in
        *" $f "*) echo "SKIP $f"; continue ;;
    esac
    ok=0
    for try in 1 2 3; do
        upload "$f" && { ok=1; break; }
        echo "     重试 $f ($try/3)"
        sleep 8
    done
    [[ $ok -eq 0 ]] && echo "!!! 放弃 $f"
done
echo "全部结束"