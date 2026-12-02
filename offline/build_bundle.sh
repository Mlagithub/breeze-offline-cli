#!/usr/bin/env bash
# =============================================================================
# build_bundle.sh —— 在【联网】的 Linux x86_64 机器上构建离线安装包
#   （Ubuntu 22.04 / WSL2 均可。构建机不需要 GPU。）
#
# 构建机需要：
#   docker          构建 breeze-tts A100(sm80) 镜像并 docker save
#   python3.10      预装 Python 依赖到 01_pylibs（目标机不需要 pip）
#   node >= 22      建议 24.x（与目标机 v24.14.0 同主版本）
#   git / tar / gzip
#   可选：hf CLI（下载权重）、apt（下载 nvidia-container-toolkit 等 deb）
#
# 用法：
#   ./build_bundle.sh [--out DIR] [--skip-docker] [--skip-weights]
#                     [--skip-shengchang] [--with-native-tts]
#                     [--torch-index URL] [--py python3.10] [--app-src DIR]
#
# 产物：<out>/breeze-offline/ 目录 + <out>/breeze-offline-bundle.tar.gz
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SRC="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/dist"
PY=python3.10
TORCH_INDEX="https://download.pytorch.org/whl/cu124"
SKIP_DOCKER=0; SKIP_WEIGHTS=0; SKIP_SHENGCHANG=0; WITH_NATIVE_TTS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift;;
    --py) PY="$2"; shift;;
    --app-src) APP_SRC="$2"; shift;;
    --skip-docker) SKIP_DOCKER=1;;
    --skip-weights) SKIP_WEIGHTS=1;;
    --skip-shengchang) SKIP_SHENGCHANG=1;;
    --with-native-tts) WITH_NATIVE_TTS=1;;
    --torch-index) TORCH_INDEX="$2"; shift;;
    *) echo "unknown arg: $1"; exit 2;;
  esac
  shift
done

BUNDLE="$OUT/breeze-offline"
WORK="$OUT/_work"
LOGF="$OUT/build.log"
mkdir -p "$BUNDLE"/{01_pylibs,02_models,03_shengchang,04_docker,05_debs,06_app} "$WORK"
: > "$LOGF"

ok()   { echo "[OK]   $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; exit 1; }
run()  { "$@" >>"$LOGF" 2>&1 || fail "$* 失败，详见 $LOGF"; }

echo "== 构建机预检 =="
command -v git    >/dev/null || fail "缺 git"
command -v tar    >/dev/null || fail "缺 tar"
"$PY" -c 'import sys; assert sys.version_info[:2]==(3,10), sys.version' 2>/dev/null \
  || fail "$PY 必须是 Python 3.10（目标机是 3.10，wheel 才匹配）"
ok "python: $($PY -V)"
NM=$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)
[ "$NM" -ge 22 ] || warn "node 未检测到或 <22（shengchang 需要 >=22.5，目标机是 24.14.0）"
if [ "$SKIP_DOCKER" -eq 0 ]; then
  command -v docker >/dev/null || fail "缺 docker（或加 --skip-docker 改走原生 Python 路线）"
  docker info >/dev/null 2>&1 || fail "docker daemon 未运行"
  ok "docker: $(docker -v)"
fi

echo
echo "== 1/6 克隆仓库 =="
[ -d "$WORK/breeze-tts/.git" ] || run git clone --depth 1 https://github.com/breezeblue-ai/breeze-tts "$WORK/breeze-tts"
ok "breeze-tts 已就绪"
if [ "$SKIP_SHENGCHANG" -eq 0 ]; then
  [ -d "$WORK/shengchang-ai-studio/.git" ] || run git clone --depth 1 https://github.com/yanjiliang/shengchang-ai-studio "$WORK/shengchang-ai-studio"
  ok "shengchang-ai-studio 已就绪"
fi

echo
echo "== 2/6 构建 breeze-tts 镜像（A100/A800 = sm80）并导出 =="
if [ "$SKIP_DOCKER" -eq 1 ]; then
  warn "跳过 Docker（--skip-docker）"
else
  ( cd "$WORK/breeze-tts" && FLASH_ATTN_CUDA_ARCHS=80 bash docker/build.sh ) >>"$LOGF" 2>&1 \
    || fail "镜像构建失败，详见 $LOGF"
  IMG="${BREEZE_IMAGE:-}"
  if [ -z "$IMG" ]; then
    IMG=$(docker images --format '{{.Repository}}:{{.Tag}}|{{.CreatedAt}}' \
          | grep -i breeze | sort -t'|' -k2 | tail -1 | cut -d'|' -f1)
  fi
  [ -n "$IMG" ] || fail "无法确定镜像名；docker images 里确认后用 BREEZE_IMAGE=仓库:标签 重跑"
  docker tag "$IMG" breeze-tts:a100-sm80 >>"$LOGF" 2>&1
  ok "镜像 $IMG -> breeze-tts:a100-sm80，导出中（数 GB，耐心等）"
  docker save breeze-tts:a100-sm80 | gzip > "$BUNDLE/04_docker/breeze-tts-a100.tar.gz"
  ok "导出 $(du -h "$BUNDLE/04_docker/breeze-tts-a100.tar.gz" | cut -f1)"
  echo "breeze-tts:a100-sm80" > "$BUNDLE/04_docker/IMAGE_TAG.txt"
fi

echo
echo "== 3/6 预装 Python 依赖到 01_pylibs（目标机免 pip）=="
PLAT=(--platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --platform any
      --python-version 3.10 --implementation cp --abi cp310 --only-binary=:all:)
"$PY" -m pip install --target "$BUNDLE/01_pylibs/app" "${PLAT[@]}" \
      -r "$APP_SRC/adapter/requirements.txt" -r "$APP_SRC/stress/requirements.txt" \
      >>"$LOGF" 2>&1 || fail "adapter 依赖预装失败，详见 $LOGF"
ok "01_pylibs/app（adapter + 压测依赖）"

if [ "$WITH_NATIVE_TTS" -eq 1 ]; then
  warn "原生 Python 路线：flash-attn 等源码包装不进 wheel，缺失清单见 native_missing.txt；Docker 路线仍是主力"
  mkdir -p "$BUNDLE/01_pylibs/breeze-tts" "$BUNDLE/06_app"
  : > "$OUT/native_missing.txt"
  grep -vE '^\s*(#|$)' "$WORK/breeze-tts/requirements.txt" | while read -r line; do
    "$PY" -m pip install --target "$BUNDLE/01_pylibs/breeze-tts" "${PLAT[@]}" \
          --extra-index-url "$TORCH_INDEX" "$line" >>"$LOGF" 2>&1 \
      || echo "$line" >> "$OUT/native_missing.txt"
  done
  cp -r "$WORK/breeze-tts/breeze_infer" "$BUNDLE/06_app/breeze_infer" 2>/dev/null
  cp    "$WORK/breeze-tts/requirements.txt" "$BUNDLE/06_app/breeze-tts-requirements.txt"
  [ -s "$OUT/native_missing.txt" ] && warn "原生路线缺失: $(paste -sd, "$OUT/native_missing.txt")"
fi

echo
echo "== 4/6 打包 shengchang（含 node_modules 与前端构建产物）=="
if [ "$SKIP_SHENGCHANG" -eq 1 ]; then
  warn "跳过 shengchang"
else
  ( cd "$WORK/shengchang-ai-studio" && { npm ci || npm install; } ) >>"$LOGF" 2>&1 \
    || fail "npm 安装失败，详见 $LOGF"
  ( cd "$WORK/shengchang-ai-studio" && npm run build ) >>"$LOGF" 2>&1 \
    || warn "npm run build 失败，目标机需改用 npm run dev"
  tar -czf "$BUNDLE/03_shengchang/shengchang-ai-studio.tar.gz" \
      --exclude '.git' -C "$WORK" shengchang-ai-studio
  ok "shengchang 打包 $(du -h "$BUNDLE/03_shengchang/shengchang-ai-studio.tar.gz" | cut -f1)"
fi

echo
echo "== 5/6 下载模型权重与 deb =="
if [ "$SKIP_WEIGHTS" -eq 1 ]; then
  warn "跳过权重（--skip-weights）"
elif [ -f "$BUNDLE/02_models/breeze-tts-2/model-00001-of-00002.safetensors" ]; then
  ok "权重已存在，跳过"
else
  if command -v hf >/dev/null 2>&1; then
    hf download BreezeBlue/breeze-tts-2 --local-dir "$BUNDLE/02_models/breeze-tts-2" >>"$LOGF" 2>&1 || true
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download BreezeBlue/breeze-tts-2 --local-dir "$BUNDLE/02_models/breeze-tts-2" >>"$LOGF" 2>&1 || true
  else
    "$PY" -m pip install -q "huggingface_hub[cli]" >>"$LOGF" 2>&1
    "$PY" -m huggingface_hub.commands.huggingface_cli download BreezeBlue/breeze-tts-2 \
         --local-dir "$BUNDLE/02_models/breeze-tts-2" >>"$LOGF" 2>&1 || true
  fi
  [ -f "$BUNDLE/02_models/breeze-tts-2/model-00001-of-00002.safetensors" ] \
    || warn "权重未就位：手动下载 BreezeBlue/breeze-tts-2 放入 02_models/breeze-tts-2/"
  ok "权重目录：$(du -sh "$BUNDLE/02_models" | cut -f1)"
fi

if command -v apt-get >/dev/null 2>&1; then
  # DEB_APT_OPTS 可指定备用 apt 源（CI 上为 target 机发行版下载 deb 时使用）
  # shellcheck disable=SC2086
  ( cd "$BUNDLE/05_debs" && apt-get download $DEB_APT_OPTS \
      nvidia-container-toolkit nvidia-container-toolkit-base \
      libnvidia-container-tools libnvidia-container1 \
      python3-pip python3-setuptools python3-wheel python3.10-venv ) >>"$LOGF" 2>&1 \
    || warn "apt download 部分失败（nvidia 源需先在构建机配置），缺的 deb 按 README 手动补"
  ls "$BUNDLE/05_debs"/*.deb >/dev/null 2>&1 && ok "deb $(ls "$BUNDLE/05_debs"/*.deb | wc -l) 个"
else
  warn "无 apt，跳过 deb（目标机若已有 nvidia-container-toolkit 可忽略）"
fi

echo
echo "== 6/6 汇总应用代码与脚本 =="
rm -rf "$BUNDLE/06_app/adapter" "$BUNDLE/06_app/stress"
cp -r "$APP_SRC/adapter" "$BUNDLE/06_app/adapter"
cp -r "$APP_SRC/stress"  "$BUNDLE/06_app/stress"
find "$BUNDLE/06_app" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null
cp "$SCRIPT_DIR/target_install.sh" "$SCRIPT_DIR/target_service.sh" "$SCRIPT_DIR/README.md" "$BUNDLE/"

# 脚本统一 LF + 可执行位（Windows 编辑过的文件防 CRLF）
find "$BUNDLE" -name '*.sh' -exec sed -i 's/\r$//' {} +
find "$BUNDLE" -name '*.sh' -exec chmod +x {} +

( cd "$BUNDLE" && find . -type f ! -name sha256sums.txt -exec sha256sum {} + ) > "$BUNDLE/sha256sums.txt"

echo
echo "== 产物 =="
du -sh "$BUNDLE"/* | sed 's/^/  /'
tar -czf "$OUT/breeze-offline-bundle.tar.gz" -C "$OUT" breeze-offline
ok "最终包: $OUT/breeze-offline-bundle.tar.gz ($(du -h "$OUT/breeze-offline-bundle.tar.gz" | cut -f1))"
echo "  传输到目标机后: tar -xzf breeze-offline-bundle.tar.gz && cd breeze-offline && ./target_install.sh"
