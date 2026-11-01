set -e
cd /workspaces/repository
python3 - <<'PY'
import datetime as dt,json,subprocess as sp
from pathlib import Path
repo=Path('/workspaces/repository')
run=dt.datetime.now(dt.timezone.utc).strftime('2026-11-01-%H%M%SZ-canonical-kernel')
folder=repo/'docs/test-results'/run;folder.mkdir()
work=Path('/workspaces/build/tests')/run/'workspaces';work.mkdir(parents=True)
commit=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
sp.run(['git','clone','--quiet','--local',str(repo),str(work/'repository')],check=True)
sp.run(['git','-C',str(work/'repository'),'checkout','--quiet','--detach',commit],check=True)
assert not sp.check_output(['git','-C',str(work/'repository'),'status','--porcelain'])
# Select an already-published public kernel as an explicit test input, solely
# inside this disposable snapshot. Never edit the canonical product pin.
config=work/'repository/kernel/sources.env';text=config.read_text()
pin=dict(line.split('=',1) for line in text.splitlines() if line and not line.startswith('#'))
subject='d2d392a2e8caff8ce42baa29c460f75d9aba5ed4'
config.write_text(text.replace('LINUX_COMMIT='+pin['LINUX_COMMIT'],'LINUX_COMMIT='+subject))
for name in ('build','logs','src','venvs'):(work/name).mkdir()
sp.run(['git','clone','--quiet','--local','--no-checkout','/workspaces/src/linux',str(work/'src/linux')],check=True)
sp.run(['git','-C',str(work/'src/linux'),'checkout','--quiet','--detach',subject],check=True)
metadata=dict(run=run,suite='kernel',status='running',project_commit=commit,
 source_subject=subject,original_project_pin=pin['LINUX_COMMIT'],sandbox=str(work),
 classification='Explicit pre-release public-fork kernel component validation, not consolidated project/serving acceptance',
 test_input_override='Only kernel/sources.env LINUX_COMMIT inside the disposable test snapshot; canonical repository product files preserved',
 jobs=4,guest_mib=1024,vcpus=4)
(folder/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
script=Path('/workspaces/build/tests')/(run+'.sh')
script.write_text(f'''#!/bin/bash
cd /workspaces/repository || exit
unshare --mount --propagation private bash {work}/repository/tests/sandbox.sh {work} kernel > {folder}/runner.log 2>&1
status=$?
python3 - {folder} {work} "$status" <<'REPORT'
import gzip,json,shutil,sys
from pathlib import Path
folder,work,status=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
generated=work/'repository/docs/test-results'
if (generated/'evidence').exists():shutil.copytree(generated/'evidence',folder/'evidence')
result=json.loads((generated/'kernel.json').read_text()) if (generated/'kernel.json').exists() else {{'status':'fail','error':'Suite did not emit a result; see runner.log'}}
(folder/'kernel.json').write_text(json.dumps(result,indent=2)+'\\n')
meta=json.loads((folder/'run.json').read_text());meta.update(status=result['status'],exit_code=status);(folder/'run.json').write_text(json.dumps(meta,indent=2)+'\\n')
(folder/'summary.md').write_text('# Canonical source-only kernel: '+result['status']+'\\n\\nExplicit public-fork component validation; no consolidated serving/rebase acceptance claimed. See run.json, kernel.json and evidence.\\n')
for path in (folder/'evidence').glob('*.log'):
 if path.stat().st_size>100000:
  with path.open('rb') as src,gzip.open(str(path)+'.gz','wb') as dst:shutil.copyfileobj(src,dst)
  path.unlink()
print('CANONICAL_KERNEL_RESULT',result['status'])
REPORT
exit "$status"
''')
script.chmod(0o755)
with (folder/'controller.log').open('w') as log:
 proc=sp.Popen(['bash',str(script)],stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True)
print('CANONICAL_KERNEL',run,'PID',proc.pid)
PY