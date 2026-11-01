#!/usr/bin/env bash
set -uo pipefail
cd /workspaces/repository || exit
sandbox=/workspaces/build/tests/2026-10-31-000518Z-578011/workspaces
result=docs/test-results/2026-10-31-0012-runtime
harness_commit=$(git rev-parse HEAD)
unshare --mount --propagation private bash -s -- "$sandbox" <<'NS'
set -euo pipefail
sandbox=$1
mount --bind /workspaces/venvs "$sandbox/venvs"
mount -o remount,bind,ro "$sandbox/venvs"
mount --rbind "$sandbox" /workspaces
cd /workspaces/repository
python3 - <<'PY'
import json
from pathlib import Path
assert json.loads(Path('docs/test-results/unit.json').read_text())['status']=='pass'
PY
exec python3 tests/run.py --inside integration_acceptance
NS
status=$?
python3 - "$sandbox" "$result" "$harness_commit" "$status" <<'PY'
import gzip,json,shutil,sys
from pathlib import Path
sandbox,folder,harness,status=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4])
folder.mkdir(parents=True,exist_ok=True)
out=folder/'evidence';out.mkdir(exist_ok=True)
generated=sandbox/'repository/docs/test-results'
for p in (generated/'evidence').glob('integration-*'):
    shutil.copy2(p,out/p.name)
for name in ('start_thread','user_mode_thread'):
    import subprocess
    (out/(name+'.disassembly.log')).write_text(subprocess.check_output(['objdump','-d','--disassemble='+name,str(sandbox/'build/serve/kernel/vmlinux')],text=True))
result=json.loads((generated/'integration_acceptance.json').read_text())
result.update(suite='integration',run=folder.name,product_commit='70efad4',harness_commit=harness,
              build_origin_run='2026-10-31-000518Z-578011',
              mode='Follow-up runtime acceptance of the same clean-built image; only test harness updated',
              evidence=str(out.relative_to(Path('docs/test-results'))),owning_lane='serve')
result['static']=json.loads((out/'integration-static.json').read_text())
if (out/'integration-results.json').exists():
    runtime=json.loads((out/'integration-results.json').read_text())
    result['runtime_status']='pass' if runtime.get('pass') else 'fail'
    result['runtime_acceptance']='evidence/integration-results.json'
for path in out.glob('*.log'):
    if path.stat().st_size>100000:
        with path.open('rb') as source,gzip.open(str(path)+'.gz','wb') as target: shutil.copyfileobj(source,target)
        path.unlink()
(folder/'integration.json').write_text(json.dumps(result,indent=2)+'\n')
(folder.parent/'2026-10-31-integration.json').write_text(json.dumps(result,indent=2)+'\n')
summary=f'# Integration: {result["status"]}\n\nStatic image acceptance: {result["static"]["static_status"]}. Runtime: {result.get("runtime_status","incomplete")}.\n\nThe serve image retains start_thread and user_mode_thread. See integration.json, evidence, and the owning-lane report.\n'
(folder/'summary.md').write_text(summary)
(folder.parent/'2026-10-31-integration.md').write_text(summary)
print(summary)
PY
exit "$status"
