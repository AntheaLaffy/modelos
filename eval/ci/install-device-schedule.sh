#!/bin/bash
# Install on the g485 runner pod; its cron dispatches both GPU workflows.
set -euo pipefail
state=/workspaces/.agent-state/actions-runner/device-schedule
mkdir -p "$state/crontabs"
install -m 755 "$(dirname "$0")/device-dispatch.sh" "$state/dispatch.sh"
cat > "$state/crontabs/root" <<'CRON'
SHELL=/bin/bash
0 * * * * /workspaces/.agent-state/actions-runner/device-schedule/dispatch.sh modelos-g485 >> /workspaces/.agent-state/actions-runner/device-schedule/dispatch.log 2>&1
30 * * * * /workspaces/.agent-state/actions-runner/device-schedule/dispatch.sh modelos-lab >> /workspaces/.agent-state/actions-runner/device-schedule/dispatch.log 2>&1
CRON
if [ -x /workspaces/.agent-state/actions-runner-unit/start.sh ]; then
  echo '* * * * * /workspaces/.agent-state/actions-runner-unit/start.sh >> /workspaces/.agent-state/actions-runner-unit/start.log 2>&1' >> "$state/crontabs/root"
fi
touch "$state/crontabs"
cat > "$state/start.sh" <<'START'
#!/bin/bash
set -euo pipefail
export TZ=UTC
state=/workspaces/.agent-state/actions-runner/device-schedule
exec 8>"$state/daemon.lock"
flock -n 8 || exit 0
exec /usr/bin/busybox crond -f -l 8 -L "$state/cron.log" -c "$state/crontabs"
START
chmod 755 "$state/start.sh"
python3 - <<'PYTHON'
from pathlib import Path
runner = Path('/workspaces/.agent-state/actions-runner/run.sh')
text = runner.read_text()
start = 'nohup setsid /workspaces/.agent-state/actions-runner/device-schedule/start.sh </dev/null >>/workspaces/.agent-state/actions-runner/device-schedule/start.log 2>&1 &\n'
if start not in text:
    runner.write_text(text.replace('#!/bin/bash\n', '#!/bin/bash\n' + start, 1))
PYTHON
nohup setsid "$state/start.sh" </dev/null >>"$state/start.log" 2>&1 &
