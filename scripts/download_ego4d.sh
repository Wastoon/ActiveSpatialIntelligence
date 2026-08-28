#!/usr/bin/env bash
set -euo pipefail

# Ego4D 官方 CLI 下载封装。
# 需要先完成 Ego4D 数据协议申请，并在本机配置 AWS 凭证：
#   python -m awscli configure --profile ego4d
#
# 常用示例：
#   ./scripts/download_ego4d.sh annotations
#   ./scripts/download_ego4d.sh video_540ss annotations
#   EGO4D_AWS_PROFILE=ego4d ./scripts/download_ego4d.sh clips annotations

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${EGO4D_OUTPUT_DIR:-/mnt/bn/kmno4/data/ego4d}"
AWS_PROFILE="${EGO4D_AWS_PROFILE:-ego4d}"
VERSION="${EGO4D_VERSION:-v2}"

if [[ "$#" -gt 0 ]]; then
  DATASETS=("$@")
else
  DATASETS=(annotations)
fi

mkdir -p "${OUTPUT_DIR}"

if ! python - "${AWS_PROFILE}" <<'PY'
import sys
import boto3
from botocore.exceptions import ProfileNotFound

profile = sys.argv[1]
try:
    boto3.session.Session(profile_name=profile)
except ProfileNotFound:
    raise SystemExit(1)
PY
then
  cat >&2 <<EOF
Ego4D AWS profile '${AWS_PROFILE}' 未配置，无法开始下载。

请先在本机完成 Ego4D 数据协议申请，然后配置官方分配的 AWS 凭证：
  python -m awscli configure --profile ${AWS_PROFILE}

如你使用的是 default profile，可这样运行：
  EGO4D_AWS_PROFILE=default $0 ${DATASETS[*]}

下载目录已准备好：${OUTPUT_DIR}
EOF
  exit 2
fi

python -m ego4d.cli.cli \
  --output_directory "${OUTPUT_DIR}" \
  --version "${VERSION}" \
  --aws_profile_name "${AWS_PROFILE}" \
  --datasets "${DATASETS[@]}" \
  --metadata \
  --yes
