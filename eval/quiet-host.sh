#!/usr/bin/env bash
# Run on g485 OUTSIDE the Workspace. Cordon/uncordon is a separate coordinator step.
set -euo pipefail
usage() {
 cat <<'EOF'
Usage: sudo quiet-host.sh --log DIR [--allow-pid HOST_PID ...] [--wait-seconds 600] -- COMMAND ...
Stops only the requested timers, refuses other lane/build/VM processes, waits
for 1-minute load <0.5, records the host, runs COMMAND, restores prior timer
activity on success/failure/signals. Does not cordon, disable/mask units,
change governors/clocks or kill other lanes. allow-pid permits only that
exact host PID, not its lane children.
EOF
}
log= wait_seconds=600
allow=()
while (($#)); do
 case "$1" in
  --help|-h) usage; exit 0;;
  --log) log=$2; shift 2;;
  --allow-pid) allow+=("$2"); shift 2;;
  --wait-seconds) wait_seconds=$2; shift 2;;
  --) shift; break;;
  *) usage >&2; exit 2;;
 esac
done
[[ $EUID == 0 && -n $log && $# -gt 0 ]] || { usage >&2; exit 2; }
[[ -d /run/systemd/system ]] || { echo 'Run this on the host, outside the Workspace.' >&2; exit 2; }
mkdir -p "$log"; chmod 700 "$log"
exec 9>/run/modelos-eval-quiet.lock
flock -n 9 || { echo 'Another quiet-host run is active.' >&2; exit 2; }
active=(); child=
cleanup() {
 status=$?
 trap - EXIT INT TERM
 if [[ -n ${child:-} ]] && kill -0 "$child" 2>/dev/null; then
  kill -TERM "$child" 2>/dev/null || true
  wait "$child" || true
 fi
 for unit in "${active[@]}"; do systemctl start "$unit" >>"$log/restore.log" 2>&1 || status=1; done
 date -u +%FT%TZ > "$log/end.utc"
 cat /proc/loadavg > "$log/load-after.txt"
 printf '%s\n' "$status" > "$log/exit-code.txt"
 exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%q ' "$@" > "$log/command.sh"; printf '\n' >> "$log/command.sh"
date -u +%FT%TZ > "$log/start.utc"
uname -a > "$log/uname.txt"
cat /proc/loadavg > "$log/load-before.txt"
ps -eLo pid,tid,psr,comm,args > "$log/processes-before.txt"
# Scanner runs before the command, so builds and VMs cannot be mistaken for
# this run's guest. Ignore only this wrapper and explicitly allowed controllers.
python3 - "$log" "$$" "${allow[@]}" <<'PY'
import json,os,re,sys
from pathlib import Path
out=Path(sys.argv[1]);allowed={int(x)for x in sys.argv[2:]};rows={}
for p in Path('/proc').iterdir():
 if not p.name.isdecimal():continue
 try:
  fields=(p/'stat').read_text().rsplit(')',1)[1].split();cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  rows[int(p.name)]=(int(fields[1]),cmd)
 except (OSError,ValueError):pass
pattern=re.compile(r'(^|[/ ])(qemu-system-[^ ]+|ninja|cc1|cc1plus|ld\.lld)( |$)|[/ ](make|cargo|cmake) (?:.*\b(?:build|release|bzImage|vmlinux)\b)|bash run\.sh (?:core|serve|multi|gpu|hw)\b|/\.agent-state/')
blocked=[dict(pid=pid,ppid=ppid,command=cmd)for pid,(ppid,cmd)in rows.items()if pid not in allowed and pattern.search(cmd)]
(out/'lane-check.json').write_text(json.dumps(dict(allowed=sorted(allowed),blockers=blocked),indent=2)+'\n')
if blocked:
 for r in blocked:print('Other lane/build/VM:',r['pid'],r['command'],file=sys.stderr)
 raise SystemExit(1)
PY
units=(apt-daily.timer apt-daily-upgrade.timer fwupd-refresh.timer motd-news.timer)
: > "$log/timers-before.txt"
for unit in "${units[@]}"; do
 state=$(systemctl is-active "$unit" 2>/dev/null || true)
 printf '%s %s\n' "$unit" "$state" >> "$log/timers-before.txt"
 if [[ $state == active ]]; then active+=("$unit"); systemctl stop "$unit"; fi
done
# Do not interrupt an updater already in flight. Timers will be restored.
for unit in apt-daily.service apt-daily-upgrade.service fwupd-refresh.service motd-news.service; do
 if systemctl is-active --quiet "$unit"; then echo "$unit is still active; wait for it to finish." >&2; exit 1; fi
done
start=$SECONDS
while ! awk '{exit !($1 < 0.5)}' /proc/loadavg; do
 cat /proc/loadavg | tee -a "$log/load-wait.txt"
 ((SECONDS-start < wait_seconds)) || { echo 'Host load did not fall below 0.5.' >&2; exit 1; }
 sleep 5
done
cat /proc/loadavg > "$log/load-ready.txt"
ps -eLo pid,tid,psr,comm,args > "$log/processes-ready.txt"
MODELOS_EVAL_FINAL=1 "$@" & child=$!
set +e
wait "$child"; status=$?
set -e
child=
exit "$status"
