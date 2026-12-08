#!/usr/bin/env bash
# Run the web demo outside Docker.   ./app_ctl.sh start|stop|restart|status
cd "$(dirname "$0")"
PIDFILE=logs/app.pid
running() { [ -f $PIDFILE ] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; }
start() {
  running && { echo "already running (pid $(cat $PIDFILE))"; return; }
  mkdir -p logs
  HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error \
    setsid nohup .venv/bin/python app.py > logs/app.log 2>&1 < /dev/null &
  echo $! > $PIDFILE
  echo "started (pid $!), log: logs/app.log"
}
stop() {
  running && { kill "$(cat $PIDFILE)"; echo "stopped"; } || echo "not running"
  rm -f $PIDFILE
}
case "$1" in
  start) start ;;
  stop) stop ;;
  restart) stop; sleep 2; start ;;
  status) running && echo "running (pid $(cat $PIDFILE))" || echo "not running" ;;
  *) echo "usage: $0 start|stop|restart|status" ;;
esac
