#!/usr/bin/env bash
#
# run.sh — 启动 / 停止 RAG Local 服务（FastAPI API + Streamlit UI）
#
# 用法:
#   ./run.sh            启动服务（默认）
#   ./run.sh start      启动
#   ./run.sh stop       停止
#   ./run.sh restart    重启
#   ./run.sh status     查看状态
#
set -u

# 切到项目根（脚本所在目录），保证 .venv / app / data 等相对路径正确
cd "$(dirname "$0")"

PYTHON=".venv/bin/python"
HOST="127.0.0.1"
API_PORT=8000
UI_PORT=8501
RUN_DIR=".run"
mkdir -p "$RUN_DIR" logs

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

# ── 启动 ──
start() {
  [ -x "$PYTHON" ] || { echo "✗ 找不到 $PYTHON，请先创建虚拟环境并安装依赖（见 README.md）"; exit 1; }

  # API
  if port_busy "$API_PORT"; then
    echo "· 端口 $API_PORT 已被占用，跳过 API（如需重启请先 ./run.sh stop）"
  else
    echo "· 启动 API  http://$HOST:$API_PORT ..."
    nohup "$PYTHON" -m uvicorn app.server:app --host "$HOST" --port "$API_PORT" \
      > logs/api.log 2>&1 &
    echo $! > "$RUN_DIR/api.pid"
  fi

  # UI
  if port_busy "$UI_PORT"; then
    echo "· 端口 $UI_PORT 已被占用，跳过 UI（如需重启请先 ./run.sh stop）"
  else
    echo "· 启动 UI   http://$HOST:$UI_PORT ..."
    nohup "$PYTHON" -m streamlit run app/ui.py \
      --server.headless true --server.port "$UI_PORT" --browser.gatherUsageStats false \
      > logs/ui.log 2>&1 &
    echo $! > "$RUN_DIR/ui.pid"
  fi

  # 等待就绪
  echo -n "· 等待服务就绪"
  for _ in $(seq 1 60); do
    if curl -s -o /dev/null --max-time 2 "http://$HOST:$API_PORT/api/v1/health" 2>/dev/null \
       && curl -s -o /dev/null --max-time 2 "http://$HOST:$UI_PORT/" 2>/dev/null; then
      break
    fi
    echo -n "."; sleep 1
  done
  echo

  echo
  echo "✅ 服务已启动："
  echo "   API  http://$HOST:$API_PORT   (Swagger 文档: http://$HOST:$API_PORT/docs)"
  echo "   UI   http://$HOST:$UI_PORT"
  echo "   日志 logs/api.log, logs/ui.log"
  echo "   停止 ./run.sh stop"
}

# ── 停止单个进程（先 SIGTERM，超时再 SIGKILL）──
stop_one() {
  local file="$1" name="$2"
  [ -f "$RUN_DIR/$file" ] || return
  local pid; pid=$(cat "$RUN_DIR/$file")
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null
    echo "· 停止 $name (pid $pid)"
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null
      echo "· $name 强制终止"
    fi
  fi
  rm -f "$RUN_DIR/$file"
}

stop() {
  stop_one ui.pid  UI
  stop_one api.pid API
  echo "· 已停止"
}

status() {
  for entry in api.pid:API ui.pid:UI; do
    local file="${entry%%:*}" name="${entry##*:}"
    if [ -f "$RUN_DIR/$file" ] && kill -0 "$(cat "$RUN_DIR/$file")" 2>/dev/null; then
      echo "· $name 运行中 (pid $(cat "$RUN_DIR/$file"))"
    else
      echo "· $name 未运行"
    fi
  done
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; start ;;
  status)  status ;;
  *) echo "用法: ./run.sh [start|stop|restart|status]"; exit 1 ;;
esac
