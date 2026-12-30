#!/usr/bin/env bash
# Giao tasks/<id>.md cho Antigravity. Dùng: dispatch.sh <task-id> <model> [conversation-id để tiếp tục] [lời nhắn]
set -euo pipefail
cd "$(dirname "$0")/.."
id=$1 model=$2 conv=${3:-} note=${4:-}
[ -f "tasks/$id.md" ] || { echo "Thiếu tasks/$id.md" >&2; exit 2; }
mkdir -p .agy
prompt="Đọc AGENTS.md rồi thực hiện trọn vẹn tasks/$id.md. Ghi tiến độ vào handoff/$id.md. $note Trả lời cuối cùng tối đa 10 dòng."
args=(--mode auto --model "$model" --output-format json)
[ -n "$conv" ] && args+=(--conversation "$conv")
"${AGY:-$HOME/.gemini/bin/agy.exe}" "${args[@]}" -p "$prompt" > ".agy/$id.json" 2> ".agy/$id.err"
tail -c 2500 ".agy/$id.json"
