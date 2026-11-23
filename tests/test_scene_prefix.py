"""CPU scene/control fixtures: no disk I/O, model math or GPU fence proof."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock,patch
from contextlib import nullcontext
from eval import perf
from eval.scene_prefix import probe, serving_target


class PrefixFunction(unittest.TestCase):
    def test_actual_scene_invokes_probe_after_its_original_replay_once(self):
        with tempfile.TemporaryDirectory() as root:
            job=Path(root);guest=job/'guest';guest.mkdir();(guest/'eval-boot.log').write_text('SERVE_READY port=8000\n')
            model=dict(id='Qwen3-0.6B',instance=7,state='ready',live=0)
            connection=MagicMock();reply=connection.getresponse.return_value;reply.status=200
            reply.read.side_effect=lambda:json.dumps(dict(models=[model])).encode()
            launch=MagicMock();vm=launch.return_value.__enter__.return_value
            vm.run_dir=guest;vm.host='guest';vm.pid=42;vm.record={'vhost_threads':[]};vm.poll.return_value=None
            calls=[]
            def client(command,vm,log):
                config=json.loads(Path(command[1]).read_text());calls.append(config['replay'])
                Path(config['output']).write_text(json.dumps(dict(complete=16,requests=16,complete_output_tokens=1024)))
                return 0
            def observe(job,mode,cases,*rest):
                self.assertEqual(len(cases),16);self.assertEqual(len(calls),1)
                # Since 8670bce3 every replay route names its Instance, so the probe follows
                # the same URL the replay used rather than the registry head's bare /generate.
                self.assertEqual(rest[-1]['']['url'],'http://guest:8000/generate/7')
                self.assertEqual(json.loads((job/'requests.json').read_text())['complete'],16)
                raise RuntimeError('post replay probe reached')
            cfg=dict(scene=dict(model='Qwen3-0.6B'),prefix_function=dict(cache_bytes=4096),
                corpus='eval/bench/corpora/agent-trace-2k-swesmith.jsonl',ready_timeout_s=1)
            with patch.object(perf,'launch',launch),patch('http.client.HTTPConnection',return_value=connection),patch.object(perf,'_scene_client',side_effect=client),patch.object(perf,'client_affinity',return_value=nullcontext()),patch('eval.scene_prefix.probe',side_effect=observe):
                with self.assertRaisesRegex(RuntimeError,'post replay probe reached'):perf.scene(job,dict(build=dict(disk='/boot/image.raw',model_disks=[])),cfg)

    def run_case(self, job, *, refused=False, write=True, read_generation=3, copied=False):
        log=job/'guest/eval-boot.log';log.parent.mkdir();log.write_text('SERVE_READY\n')
        calls=[]
        selected = 8 if copied else 7
        corpus=Path('eval/bench/corpora/agent-trace-2k-swesmith.jsonl')
        original=corpus.read_bytes();cases=[json.loads(line) for line in original.splitlines()]
        def event(instance,generation,source,destination):
            with log.open('a') as f:f.write('ROLE_PREFIX_MOVE committed instance=%016x object=0000000000000009 generation=%016x bytes=0000000000000200 from=%s to=%s; original_disk_step\n'%(instance,generation,source,destination))
        def control(method,path):
            calls.append((method,path))
            if '/prefix-spill/' in path and write:
                event(17,3,'ram','disk');event(selected,3,'ram','disk')
            return dict(accepted=not refused,instance=selected)
        def wait(control,target,state,timeout):
            calls.append(('wait',state))
            self.assertIn(state,('ready','retained'),'owner control stats publishes retained after park')
            return dict(models=([dict(id='native-copy-8',instance=8,state=state)] if copied else [])+[dict(id='Qwen3-0.6B',instance=7,state=state)]),{}
        def requests(name,path):
            calls.append(('request',name))
            self.assertEqual(json.loads(Path(path).read_text()),cases[0])
            self.assertIn(('wait','retained'),calls)
            self.assertIn(('POST','/modelos/control/activate/%d'%selected),calls)
            event(selected,read_generation,'disk','ram')
            with log.open('a') as f:f.write('ROLE_PREFIX restored request=0000000000000001 consumed=0000000000000800 tier=ram\n')
            return dict(complete=1,complete_output_tokens=64,exact_gate_unavailable=1)
        try:
            result=probe(job,{},cases,'Qwen3-0.6B',control,requests,wait,0,{'':dict(url='http://guest/generate')} if copied else None)
            return result,calls
        finally:
            self.assertEqual(corpus.read_bytes(),original)
            self.calls=calls

    def test_real_original_corpus_row_runs_only_after_write_flush_and_park_wake(self):
        with tempfile.TemporaryDirectory() as root:
            job=Path(root);result,calls=self.run_case(job)
            self.assertTrue(result['pass_'])
            self.assertEqual((result['write_flush']['instance'],result['write_flush']['object'],result['readback']['generation']),(7,9,3))
            self.assertEqual(calls,[('wait','ready'),('POST','/modelos/control/prefix-spill/7'),('POST','/modelos/control/park/7'),('wait','retained'),('POST','/modelos/control/activate/7'),('wait','ready'),('request','prefix-probe')])
            self.assertEqual(json.loads((job/'prefix-function.json').read_text())['traffic']['complete'],1)

    def test_default_generate_probe_controls_the_copy_that_served_the_original_trace(self):
        with tempfile.TemporaryDirectory() as root:
            result,calls=self.run_case(Path(root),copied=True)
            self.assertTrue(result['pass_'])
            self.assertEqual(result['instance'],8)
            self.assertEqual(result['serving_route']['requested_target'],'Qwen3-0.6B')
            self.assertEqual(result['serving_route']['control_target'],'native-copy-8')
            self.assertIn(('POST','/modelos/control/prefix-spill/8'),calls)
            self.assertNotIn(('POST','/modelos/control/prefix-spill/7'),calls)
        stats=dict(models=[dict(id='native-copy-8',instance=8),dict(id='Qwen3-0.6B',instance=7)])
        name,route=serving_target(stats,{}, {'':dict(url='http://guest/generate/7')},'Qwen3-0.6B')
        self.assertEqual((name,route['instance']),('Qwen3-0.6B',7))

    def test_completed_probe_with_wrong_generation_does_not_claim_disk_restore(self):
        with tempfile.TemporaryDirectory() as root:
            job=Path(root)
            with self.assertRaisesRegex(RuntimeError,'no readback'):self.run_case(job,read_generation=4)
            receipt=json.loads((job/'prefix-function.json').read_text())
            self.assertFalse(receipt['pass_']);self.assertEqual(receipt['traffic']['complete'],1)
            self.assertEqual(receipt['readbacks'][0]['generation'],4)

    def test_refused_or_unfinished_spill_preserves_receipt_without_park_or_probe(self):
        for refused,write,error in [(True,False,RuntimeError),(False,False,TimeoutError)]:
            with self.subTest(refused=refused),tempfile.TemporaryDirectory() as root:
                job=Path(root)
                with self.assertRaises(error):self.run_case(job,refused=refused,write=write)
                self.assertEqual(self.calls,[('wait','ready'),('POST','/modelos/control/prefix-spill/7')])
                receipt=json.loads((job/'prefix-function.json').read_text())
                self.assertFalse(receipt['pass_']);self.assertIn('error',receipt)
