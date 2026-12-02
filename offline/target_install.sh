#!/usr/bin/env bash
# =============================================================================
# target_install.sh —— 在【离线】目标机 (Ubuntu 22.04 + A100/A800) 上安装
#   前置：docker 可用、node>=22.5、python3.10、ffmpeg 在 PATH；NVIDIA 驱动已装
#   用法：解包后 cd breeze-offline && ./target_install.sh
#   安装位置：$BREEZE_HOME（默认 ~/breeze，可用环境变量覆盖）
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREEZE_HOME="${BREEZE_HOME:-$HOME/breeze}"
LOGF="$HERE/install.log"; : > "$LOGF"

ok()   { echo "[OK]   $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; exit 1; }
run()  { "$@" >>"$LOGF" 2>&1 || fail "$* 失败，详见 $LOGF"; }

echo "== 目标机预检 =="
command -v docker   >/dev/null || fail "缺 docker"
command -v node     >/dev/null || fail "缺 node"
command -v python3  >/dev/null || fail "缺 python3"
command -v ffmpeg   >/dev/null || fail "缺 ffmpeg（shengchang 混音必需）"
NODE_MAJ=$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)
[ "$NODE_MAJ" -ge 22 ] || fail "node 需要 >=22.5（当前 $(node -v 2>/dev/null || echo 无)）"
ok "node $(node -v) / python3 $(python3 -V) / docker $(docker -v 2>/dev/null | cut -d, -f1)"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi 不存在：NVIDIA 驱动未安装"
fi
nvidia-smi >>"$LOGF" 2>&1 || fail "nvidia-smi 运行失败，检查驱动"
DRIVER_MAJ=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRIVER_MAJ:-0}" -lt 525 ]; then
  warn "驱动 $DRIVER_MAJ < 525，可能跑不了 CUDA 12 镜像；确认镜像 CUDA 版本与驱动匹配"
fi
ok "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

echo
echo "== 1/6 安装 deb（可选，已装的会被 dpkg 跳过/容忍失败）=="
if ls "$HERE"/05_debs/*.deb >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    sudo dpkg -i "$HERE"/05_debs/*.deb >>"$LOGF" 2>&1 || warn "部分 deb 安装失败（多数是已安装或依赖顺序），详见 $LOGF；关键的是 nvidia-container-toolkit 四件套"
  else
    dpkg -i "$HERE"/05_debs/*.deb >>"$LOGF" 2>&1 || warn "部分 deb 安装失败，详见 $LOGF"
  fi
  ok "deb 处理完成"
else
  warn "无 05_debs，跳过（目标机已有 nvidia-container-toolkit 则无需此步）"
fi

echo
echo "== 2/6 配置 docker NVIDIA runtime =="
if docker info 2>/dev/null | grep -qi nvidia; then
  ok "docker 已带 nvidia runtime"
else
  if command -v nvidia-container-runtime >/dev/null 2>&1 || command -v nvidia-ctk >/dev/null 2>&1; then
    if command -v nvidia-ctk >/dev/null 2>&1; then
      (sudo nvidia-ctk runtime configure --runtime=docker || nvidia-ctk runtime configure --runtime=docker) >>"$LOGF" 2>&1 \
        || warn "nvidia-ctk 配置失败，请手动写 /etc/docker/daemon.json 后重启 docker"
    else
      DAEMON=/etc/docker/daemon.json
      if [ -f "$DAEMON" ]; then
        warn "$DAEMON 已存在，请手动加入：{\"runtimes\":{\"nvidia\":{\"path\":\"nvidia-container-runtime\",\"runtimeArgs\":[]}}}"
      else
        echo '{"runtimes":{"nvidia":{"path":"nvidia-container-runtime","runtimeArgs":[]}}}' | sudo tee "$DAEMON" >/dev/null
      fi
    fi
    (sudo systemctl restart docker 2>/dev/null || sudo service docker restart) >>"$LOGF" 2>&1 \
      || fail "docker 重启失败"
    docker info 2>/dev/null | grep -qi nvidia && ok "nvidia runtime 已生效" || warn "docker info 里仍无 nvidia，GPU 容器可能起不来"
  else
    warn "未装 nvidia-container-toolkit：GPU 容器无法启动。离线装法见 README「排错」第 1 条"
  fi
fi

echo
echo "== 3/6 部署目录 =="
mkdir -p "$BREEZE_HOME"/{app,pylibs,models,logs,run}
run cp -r "$HERE/01_pylibs/app" "$BREEZE_HOME/pylibs/app"
run rm -rf "$BREEZE_HOME/app/adapter" "$BREEZE_HOME/app/stress"
run cp -r "$HERE/06_app/adapter" "$BREEZE_HOME/app/adapter"
run cp -r "$HERE/06_app/stress"  "$BREEZE_HOME/app/stress"

if [ -f "$HERE/03_shengchang/shengchang-ai-studio.tar.gz" ]; then
  run rm -rf "$BREEZE_HOME/app/shengchang-ai-studio"
  run tar -xzf "$HERE/03_shengchang/shengchang-ai-studio.tar.gz" -C "$BREEZE_HOME/app"
  ok "shengchang 部署到 $BREEZE_HOME/app/shengchang-ai-studio"
else
  warn "无 shengchang 包，跳过"
fi

if [ -d "$HERE/02_models/breeze-tts-2" ] && ls "$HERE"/02_models/breeze-tts-2/*.safetensors >/dev/null 2>&1; then
  run rm -rf "$BREEZE_HOME/models/breeze-tts-2"
  run cp -r "$HERE/02_models/breeze-tts-2" "$BREEZE_HOME/models/breeze-tts-2"
  ok "权重部署到 $BREEZE_HOME/models/breeze-tts-2"
else
  fail "缺权重：02_models/breeze-tts-2 里没有 safetensors。构建时加权重或手动放置"
fi
# 校验完整性
( cd "$HERE" && sha256sum -c sha256sums.txt --quiet ) >>"$LOGF" 2>&1 \
  && ok "sha256 校验通过" || warn "sha256 校验有出入（传输损坏或文件被更新过），详见 $LOGF"

echo
echo "== 4/6 导入 docker 镜像 =="
if [ -f "$HERE/04_docker/breeze-tts-a100.tar.gz" ]; then
  gunzip -c "$HERE/04_docker/breeze-tts-a100.tar.gz" | docker load >>"$LOGF" 2>&1 || fail "docker load 失败，详见 $LOGF"
  ok "镜像已导入: breeze-tts:a100-sm80"
else
  fail "缺 04_docker/breeze-tts-a100.tar.gz"
fi

echo
echo "== 5/6 生成运行配置 =="
cat > "$BREEZE_HOME/env.sh" <<EOF
export BREEZE_HOME="$BREEZE_HOME"
export BREEZE_IMAGE="breeze-tts:a100-sm80"
export BREEZE_MODEL_DIR="$BREEZE_HOME/models/breeze-tts-2"
export BREEZE_API="http://127.0.0.1:7860"
export BREEZE_PORT="4180"
export PYTHONPATH="$BREEZE_HOME/pylibs/app"
export HF_HUB_OFFLINE=1
EOF
ok "配置写入 $BREEZE_HOME/env.sh"

echo
echo "== 6/6 冒烟 =="
"$HERE/target_service.sh" smoke || true

cat <<'EOF'

安装完成。启动：  ./target_service.sh start
查看状态：        ./target_service.sh status
冒烟测试：        ./target_service.sh smoke
全部日志：        ~/breeze/logs/

启动后在浏览器（目标机本机或经代理）打开声场，进「设置」：
  1) 语音引擎选「本机 Breeze」，地址 http://127.0.0.1:4180
  2) 文本模型填内网 DeepSeek-4.1-flash 的 OpenAI 兼容 Base URL / Key / 模型名，
     点「测试连接」（注意该模型输出上限需 >= 16k token，供小说拆解用）
EOF
