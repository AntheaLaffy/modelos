"""Resolve the actual bench submission, stopping at its subprocess boundary.

This is a lane preflight, not a queue gate or a simulated GPU result. No job,
guest, build or GPU context is started. The resolved scene and command use the
same bench code as the eventual submission.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from tools.paths import paths
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('--build',type=Path,default=paths['build'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('dry-run target job already exists; preserve its outputs')
    spec=importlib.util.spec_from_file_location('modelos_actual_bench',ROOT/'bench/bench.py')
    bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
    scene=bench.substitute(json.loads(bench.scene_path(args.experiment).read_text()),bench.data())
    observer=scene.get('timeline_capture',{})
    if observer and not Path(observer['library']).is_file():
        parser.error('prepare the observer separately; dry-run never compiles dependencies')
    commands=[]
    def submission(argv, **kwargs):
        commands.append(list(map(str,argv)))
        config=Path(argv[argv.index('--config')+1])
        resolved=json.loads(config.read_text())
        for item in resolved.get('artifacts',[]):
            if not Path(item['path']).exists():
                raise ValueError('Missing bench artifact: '+item['path'])
        print(json.dumps(dict(dry_run=True,gpu_started=False,command=commands[-1],
            scene=str(config),scene_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            engine=resolved.get('engine'),experiment=args.experiment),sort_keys=True))
        return 0
    invocation=SimpleNamespace(experiment=args.experiment,claim=None,all=False,
        build=args.build,output=args.output,wait=True)
    with patch.object(bench.subprocess,'call',submission):
        code=bench.cmd_run(invocation)
    if code or len(commands)!=1:
        raise RuntimeError('Expected exactly one dry-run submission')


if __name__=='__main__':main()
