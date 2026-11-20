"""An optional debugger observation beside the original native-request job.

The original boot, GPU lease, HTTP client and request-completion outcome stay
unchanged. Missing observation is recorded, never a reference or progress gate.
"""
import json
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def run_request(vm, job, selected, config, deadline):
    """Observe the original runner; only actual Work can identify Program rows.

    A cohort has no client-order to device-row correspondence. Its per-client
    histories stay separate from the debugger's actual batch/stage_selection.
    Missing observations and reference differences never change completion.
    """
    from eval.native_request import run
    with Observation(vm, job, config, deadline) as observation:
        result = run(vm, job, selected, deadline)
    receipt = observation.receipt
    step = config['step']

    def history(row, case):
        actual = row.get('output_ids', [])
        expected = case.get('output_ids')
        return dict(history_matches_reference=(len(actual) >= step and actual[:step] == expected[:step])
                    if expected is not None else None,
                    output_token_at_step=actual[step] if step < len(actual) else None)

    if selected.get('request_count', 1) == 1:
        receipt.update(history(result, selected['case']))
    else:
        cases = selected['cases']
        receipt.update(history_matches_reference=None, output_token_at_step=None,
            client_histories=[dict(client_index=i, case_id=cases[i % len(cases)]['case_id'],
                **history(row, cases[i % len(cases)])) for i, row in enumerate(result.get('requests', []))],
            history_boundary='Client index is HTTP result order, not an observed Program row; '
                'use actual batch and stage_selection for device operands')
    return result, receipt


def gpu_bar0(pci):
    found=[]
    def visit(node):
        if isinstance(node,dict):
            identity=node.get('id')
            if isinstance(identity,dict) and identity.get('vendor')==0x10de:
                found.extend(region['address'] for region in node.get('regions',[])
                    if region.get('bar')==0 and region.get('type')=='memory'
                    and region.get('size',0)>0xb830b4 and region.get('address',0)>0)
            for value in node.values():
                visit(value)
        elif isinstance(node,list):
            for value in node:
                visit(value)
    visit(pci)
    if len(found)!=1:
        raise ValueError('Observation needs the actual sole GPU BAR0 resource')
    return found[0]


def retire_address(kernel):
    lines=subprocess.check_output(['nm','-nC','--defined-only',kernel],text=True).splitlines()
    name='<modelos_models::qwen3::execution::Native>::retire'
    matches=[int(words[0],16) for line in lines
        if len(words:=line.split(maxsplit=2))==3 and words[2]==name]
    if len(matches)!=1:
        raise ValueError('Original Native retirement symbol is unavailable')
    return matches[0]


class Observation:
    def __init__(self,vm,job,config,deadline):
        self.vm=vm;self.root=job/'logits-observation';self.config=config
        self.deadline=deadline;self.process=None;self.log=None
        self.receipt=dict(observed=False,boundary=config['boundary'])

    def __enter__(self):
        self.root.mkdir()
        try:
            pci=self.vm.qmp('query-pci')
            (self.root/'pci.json').write_text(json.dumps(pci,indent=2)+'\n')
            # The QMP wrapper returns the command's return payload directly.
            config=dict(self.config,bar0=gpu_bar0(pci),repository=str(ROOT),
                retire_address=retire_address(self.config['kernel']))
            (self.root/'inputs.json').write_text(json.dumps(config,indent=2)+'\n')
            socket=self.root/'debug.sock'
            response=self.vm.qmp('human-monitor-command',{'command-line':
                'gdbserver unix:'+str(socket)+',server=on,wait=off'})
            (self.root/'server.json').write_text(json.dumps(response)+'\n')
            helper=ROOT/'tests/observe_logits_gdb.py'
            script=self.root/'observe.gdb'
            script.write_text('set pagination off\nset confirm off\nset remotetimeout 15\n'
                'file '+config['kernel']+'\ntarget remote '+str(socket)+'\npython\n'
                'exec(compile(open('+repr(str(helper))+').read(),'+repr(str(helper))+',"exec"))\n'
                'observe('+repr(str(self.root))+')\nend\nquit\n')
            self.log=(self.root/'gdb.log').open('w')
            self.process=subprocess.Popen(['gdb','-q','-nx','-batch','-x',str(script)],
                stdout=self.log,stderr=subprocess.STDOUT)
            while not (self.root/'armed.json').exists():
                if self.process.poll() is not None:
                    raise RuntimeError('Debugger did not arm; request still runs normally')
                if time.monotonic()>=self.deadline:
                    raise TimeoutError('Original deadline reached before debugger armed')
                time.sleep(.01)
        except Exception as error:
            self.receipt['error']=repr(error)
            self.close()
        return self

    def close(self):
        try:
            self._close()
        except Exception as error:
            self.receipt['cleanup_error']=repr(error)
            (self.root/'result.json').write_text(json.dumps(self.receipt,indent=2)+'\n')

    def _close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            self.vm.qmp('cont')
        if self.log is not None:
            self.log.close();self.log=None
        result=self.root/'result.json'
        if result.exists():
            self.receipt=json.loads(result.read_text())
        if self.process is not None:
            self.receipt['debugger_returncode']=self.process.returncode
        result.write_text(json.dumps(self.receipt,indent=2)+'\n')

    def __exit__(self,*error):
        self.close()
