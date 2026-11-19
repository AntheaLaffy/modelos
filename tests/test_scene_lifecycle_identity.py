"""Run the actual scene lifecycle against three registered Image identities."""
import json
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock,patch
from eval import perf


class SceneLifecycleIdentity(unittest.TestCase):
    def test_three_image_scene_unloads_and_loads_the_named_instance(self):
        # Registry insertion order makes Flash first; stats order must not
        # supply a model selector to a name the scene explicitly gave us.
        orders=[("Qwen3.8-Flash-Next","Qwen3-8B","Qwen3-0.6B"),
                ("Qwen3-8B","Qwen3-0.6B","Qwen3.8-Flash-Next")]
        for order,(initial,refused) in itertools.product(orders,[("ready",False),("loading",False),("ready",True)]):
            with self.subTest(order=order,initial=initial,refused=refused),tempfile.TemporaryDirectory() as root:
                job=Path(root);guest=job/'guest';guest.mkdir()
                (guest/'eval-boot.log').write_text('SERVE_READY port=8000\n')
                ids={'Qwen3-0.6B':1,'Qwen3-8B':2,'Qwen3.8-Flash-Next':3}
                states={name:'ready' for name in ids};states['Qwen3-8B']='unloaded';states['Qwen3-0.6B']=initial
                calls=[]
                class Connection:
                    def close(self):pass
                    def request(self,method,path,body):
                        calls.append((method,path));self.path=path
                        if path.startswith('/modelos/control/policy/'):
                            raise RuntimeError('named lifecycle reached target policy')
                        if method=='POST':
                            action,path_name=path.rsplit('/',1)
                            if path=='/modelos/control/unload':
                                states[order[0]]='unloaded'
                            elif action=='/modelos/control/unload':
                                if states[path_name]!='ready':raise AssertionError('unload sent before named model was ready')
                                if not refused:states[path_name]='unloaded'
                            elif action=='/modelos/control/load':states[path_name]='ready'
                    def getresponse(self):
                        if self.path=='/modelos/control/stats':
                            if sum(path=='/modelos/control/stats' for _,path in calls)>1 and not any(method=='POST' for method,_ in calls):
                                states['Qwen3-0.6B']='ready'
                            if any(method=='POST' for method,_ in calls):
                                if states['Qwen3-0.6B']!='unloaded':
                                    raise AssertionError('scene unloaded a different registered Instance')
                            value={'models':[dict(id=name,instance=ids[name],state=states[name])for name in order]}
                        else:value={'accepted':not refused,'instance':1,'state':1 if refused else 0,'error':3 if refused else 0}
                        reply=MagicMock();reply.status=200;reply.read.return_value=json.dumps(value).encode();return reply
                launch=MagicMock();vm=launch.return_value.__enter__.return_value
                vm.run_dir=guest;vm.host='guest';vm.poll.return_value=None
                inputs=dict(build=dict(disk='/boot/image.raw',model_disks=[]))
                cfg=dict(scene=dict(model='Qwen3.8-Flash-Next',unload_models=['Qwen3-0.6B'],load_models=['Qwen3-8B'],policy='strata'),ready_timeout_s=1)
                with patch.object(perf,'launch',launch),patch('http.client.HTTPConnection',return_value=Connection()):
                    expected='Scene unload refused' if refused else 'named lifecycle reached target policy'
                    with self.assertRaisesRegex(RuntimeError,expected):perf.scene(job,inputs,cfg)
                self.assertIn(('POST','/modelos/control/unload/Qwen3-0.6B'),calls)
                if refused:
                    self.assertEqual(states['Qwen3-0.6B'],'ready')
                    self.assertFalse(any('/policy/' in path for _,path in calls))
                    continue
                self.assertIn(('POST','/modelos/control/load/Qwen3-8B'),calls)
                self.assertEqual(states['Qwen3.8-Flash-Next'],'ready')
                self.assertEqual(states['Qwen3-8B'],'ready')
                self.assertIn(('POST','/modelos/control/policy/3/strata'),calls)
