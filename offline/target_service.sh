#!/usr/bin/env bash
# =============================================================================
# target_service.sh —— 目标机服务管理:  start | stop | restart | status | smoke | logs
#   breeze-tts   docker 容器,  127.0.0.1:7860
#   adapter      python3,      127.0.0.1:4180  （声场对接这个）
#   shengchang   npm,          127.0.0.1:4174(prod)/4173(dev)
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
[ -f "$HERE/env.sh" ] || { echo "先运行 target_install.sh"; exit 1; }
# shellcheck disable=SC1091
. "$HERE/env.sh"

CMD="${1:-status}"
RUN="$BREEZE_HOME/run"; LOG="$BREEZE_HOME/logs"
mkdir -p "$RUN" "$LOG"

alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

start_breeze() {
  if [ "$(docker inspect -f '{{.State.Running}}' breeze-tts 2>/dev/null)" = "true" ]; then
    echo "[OK] breeze-tts 容器已在运行"; return
  fi
  docker inspect breeze-tts >/dev/null 2>&1 && docker start breeze-tts >>"$LOG/breeze.log" 2>&1 \
    || docker run -d --name breeze-tts --restart unless-stopped \
        --gpus all --ipc=host \
        -p 127.0.0.1:7860:7860 \
        -v "$BREEZE_MODEL_DIR:/models/breeze-tts-2:ro" \
        -e HF_HUB_OFFLINE=1 \
        "$BREEZE_IMAGE" \
        python -m breeze_infer.api /models/breeze-tts-2 --host 0.0.0.0 --port 7860 \
        >>"$LOG/breeze.log" 2>&1 \
    || { echo "[FAIL] breeze-tts 容器启动失败，见 $LOG/breeze.log"; return 1; }
  echo "[OK] breeze-tts 已启动（模型加载约需 1-3 分钟，tail $LOG/breeze.log 看进度）"
}

start_adapter() {
  if alive "$RUN/adapter.pid"; then echo "[OK] adapter 已在运行"; return; fi
  (
    cd "$BREEZE_HOME/app/adapter" || exit 1
    BREEZE_API="$BREEZE_API" BREEZE_PORT="$BREEZE_PORT" HF_HUB_OFFLINE=1 \
      nohup python3 adapter.py >>"$LOG/adapter.log" 2>&1 &
    echo $! > "$RUN/adapter.pid"
  )
  sleep 1
  alive "$RUN/adapter.pid" && echo "[OK] adapter 已启动 (pid $(cat "$RUN/adapter.pid"), 端口 $BREEZE_PORT)" \
                           || { echo "[FAIL] adapter 启动失败，见 $LOG/adapter.log"; return 1; }
}

start_shengchang() {
  if alive "$RUN/shengchang.pid"; then echo "[OK] shengchang 已在运行"; return; fi
  SC="$BREEZE_HOME/app/shengchang-ai-studio"
  [ -d "$SC" ] || { echo "[SKIP] shengchang 未安装"; return; }
  MODE="run dev"; [ -f "$SC/package.json" ] && grep -q '"start"' "$SC/package.json" && [ -d "$SC/dist" ] && MODE="start"
  (
    cd "$SC" || exit 1
    nohup npm $MODE >>"$LOG/shengchang.log" 2>&1 &
    echo $! > "$RUN/shengchang.pid"
  )
  echo "[OK] shengchang 已启动（npm $MODE，日志 $LOG/shengchang.log）"
}

stop_one() {
  local name="$1" pidfile="$RUN/$1.pid"
  if alive "$pidfile"; then kill "$(cat "$pidfile")" 2>/dev/null; rm -f "$pidfile"; echo "[OK] $name 已停止"
  else rm -f "$pidfile"; echo "     $name 未在运行"; fi
}

case "$CMD" in
  start)
    start_breeze;    sleep 2
    start_adapter
    start_shengchang
    ;;
  stop)
    stop_one shengchang; stop_one adapter
    docker stop breeze-tts >/dev/null 2>&1 && echo "[OK] breeze-tts 容器已停止" || echo "     breeze-tts 容器未在运行"
    ;;
  restart) "$0" stop; sleep 2; "$0" start ;;
  logs) tail -n "${2:-50}" "$LOG/breeze.log" "$LOG/adapter.log" "$LOG/shengchang.log" 2>/dev/null ;;
  status)
    echo "breeze-tts : $(docker inspect -f '{{.State.Status}}' breeze-tts 2>/dev/null || echo 无容器)"
    alive "$RUN/adapter.pid"   && echo "adapter    : 运行中 (pid $(cat "$RUN/adapter.pid"))"   || echo "adapter    : 未运行"
    alive "$RUN/shengchang.pid" && echo "shengchang : 运行中 (pid $(cat "$RUN/shengchang.pid"))" || echo "shengchang : 未运行"
    ;;
  smoke)
    python3 - "$LOG" <<'PYEOF'
import json, sys, time, urllib.request
log = sys.argv[1]
def get(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()[:500]
    except Exception as e:
        return None, str(e)
def wait(url, tries=60, gap=2):
    for _ in range(tries):
        s, _ = get(url, 5)
        if s == 200: return True
        time.sleep(gap)
    return False

results = []
print("等待 breeze-tts 就绪 (最长 120s，模型加载慢)...")
results.append(("breeze /v1/model", wait("http://127.0.0.1:7860/v1/model", 60, 2)))
s, b = get("http://127.0.0.1:4180/health")
results.append(("adapter /health", s == 200))
if s == 200:
    h = json.loads(b)
    results.append(("adapter 上游连通(h.ok)", bool(h.get("ok"))))
    print("  voices:", h.get("voices"), " upstream:", h.get("upstream"))
results.append(("shengchang :4174 或 :4173",
               get("http://127.0.0.1:4174/")[0] == 200 or get("http://127.0.0.1:4173/")[0] == 200))

allok = True
for name, okk in results:
    print(("  [PASS] " if okk else "  [FAIL] ") + name); allok &= bool(okk)
print("SMOKE_OK" if allok else "SMOKE_FAIL")
sys.exit(0 if allok else 1)
PYEOF
    ;;
  *) echo "用法: $0 {start|stop|restart|status|smoke|logs [N]}"; exit 2 ;;
esac
