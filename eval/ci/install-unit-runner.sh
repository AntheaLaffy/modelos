#!/bin/bash
# A separate listener keeps host tests off the GPU runner's queue.
set -euo pipefail
runner=/workspaces/.agent-state/actions-runner-unit
mkdir -p "$runner"
export RUNNER_ALLOW_RUNASROOT=1
python3 - "$runner" <<'PYTHON'
import json, os, subprocess, sys, tarfile, urllib.request
from pathlib import Path
runner = Path(sys.argv[1])
env = dict(os.environ, GH_TOKEN=Path('/run/coder-owner-workspace-auth/github-token').read_text().strip())
api = 'repos/yunwei37/modelos/actions/runners/'
if not (runner / 'bin/Runner.Listener').exists():
    builds = json.loads(subprocess.check_output(['gh', 'api', api + 'downloads'], env=env))
    build = next(b for b in builds if b['os'] == 'linux' and b['architecture'] == 'x64')
    archive = runner / build['filename']
    urllib.request.urlretrieve(build['download_url'], archive)
    with tarfile.open(archive) as package:
        package.extractall(runner, filter='data')
    archive.unlink()
if not (runner / '.runner').exists():
    token = json.loads(subprocess.check_output(
        ['gh', 'api', '--method', 'POST', api + 'registration-token'], env=env))['token']
    subprocess.run(['./config.sh', '--unattended', '--url', 'https://github.com/yunwei37/modelos',
                    '--token', token, '--name', 'modelos-unit', '--labels', 'modelos-unit',
                    '--work', '_work'], cwd=runner, env=os.environ, check=True,
                   stdout=subprocess.DEVNULL)
PYTHON
cat > "$runner/start.sh" <<'START'
#!/bin/bash
set -euo pipefail
runner=/workspaces/.agent-state/actions-runner-unit
exec 8>"$runner/daemon.lock"
flock -n 8 || exit 0
# Keep the listener and every job descendant within 6 GB, beside the pod's
# existing container cgroup. The pod already delegates its memory controller.
parent=$(dirname "$(awk -F: '$1 == 0 {print $3}' /proc/self/cgroup)")
group=/sys/fs/cgroup$parent/modelos-unit
mkdir -p "$group"
echo 5000000000 > "$group/memory.high"
echo 6000000000 > "$group/memory.max"
echo 0 > "$group/memory.swap.max"
echo 1 > "$group/memory.oom.group"
echo $$ > "$group/cgroup.procs"
export RUNNER_ALLOW_RUNASROOT=1
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void
export CARGO_BUILD_JOBS=4 RUST_TEST_THREADS=1
export PATH=/workspaces/.agent-state/coordinator/bin:/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin
cd "$runner"
while :; do
    nice -n 15 ionice -c 3 ./run.sh >>listener.log 2>&1 || true
    sleep 5
done
START
chmod 755 "$runner/start.sh"
python3 - <<'PYTHON'
from pathlib import Path
runner = Path('/workspaces/.agent-state/actions-runner/run.sh')
start = 'nohup setsid /workspaces/.agent-state/actions-runner-unit/start.sh </dev/null >>/workspaces/.agent-state/actions-runner-unit/start.log 2>&1 &\n'
text = runner.read_text()
if start not in text:
    runner.write_text(text.replace('#!/bin/bash\n', '#!/bin/bash\n' + start, 1))
# The existing detached cron restarts the supervisor after a process failure.
cron = Path('/workspaces/.agent-state/actions-runner/device-schedule/crontabs/root')
line = '* * * * * /workspaces/.agent-state/actions-runner-unit/start.sh >> /workspaces/.agent-state/actions-runner-unit/start.log 2>&1\n'
text = cron.read_text()
if line not in text:
    cron.write_text(text + line)
cron.parent.touch()
PYTHON
nohup setsid "$runner/start.sh" </dev/null >>"$runner/start.log" 2>&1 &
