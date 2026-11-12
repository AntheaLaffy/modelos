"""Host-only original SDK callback coverage; never launches CUDA."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


class MemoryObservation(unittest.TestCase):
    def test_runtime_intervals_and_module_loads_cannot_bind_a_driver_launch(self):
        from tools.capture_provenance import Provenance
        index=Provenance()
        index.observe(dict(event='launch',pid=1,correlation=7,function=99,name='original',parameters=[]))
        index.observe(dict(event='graph_node',pid=1,operation=13,node=10,node_status=0,api_correlation=7,api_domain=1))
        index.observe(dict(event='module',pid=1,module_id=40,api_correlation=7,api_domain=2))
        index.observe(dict(event='callback_api',pid=1,correlation=7,domain=2))
        self.assertNotIn('api_interval',index.launches[1,7])
        self.assertEqual(index.resolve(1,10)['observed_module_ids'],[])
        index.observe(dict(event='module',pid=1,module_id=41,api_correlation=7,api_domain=1))
        index.observe(dict(event='callback_api',pid=1,correlation=7,domain=1))
        self.assertEqual(index.resolve(1,10)['observed_module_ids'],[41])
        self.assertEqual(index.counts['callback_api'],2)

    def test_runtime_driver_graph_operands_and_nested_domains(self):
        root=Path(__file__).resolve().parents[1]
        sdk=Path('/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13')
        if not (sdk/'include/cupti.h').is_file():self.skipTest('installed original CUDA13 SDK required')
        with tempfile.TemporaryDirectory() as directory:
            executable=Path(directory)/'moves'
            subprocess.run(['cc','-O2','-Wall','-Wextra','-Werror','-I'+str(sdk/'include'),str(root/'tests/capture-moves.c'),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-l:libcupti.so.13','-lpthread','-o',str(executable)],check=True)
            rows=[json.loads(s) for s in subprocess.check_output([str(executable)],text=True).splitlines()]
        self.assertFalse([r for r in rows if r['event']=='gap'])
        memory={r['correlation']:r for r in rows if r['event']=='memory_op'}
        self.assertEqual(set(memory),{100,101,103,104,105,106,110,111,112,113})
        for corr in (100,101,110):
            r=memory[corr];self.assertEqual((r['source_address'],r['destination_address'],r['bytes'],r['stream']),(0x100,0x200,8192,'0x5'))
            self.assertEqual((r['context_uid'],r['context']),(42,'0x9'))
        self.assertNotEqual(memory[100]['domain'],memory[101]['domain'])
        self.assertEqual((memory[103]['source_address'],memory[103]['destination_address'],memory[103]['graph_handle']),(0x300,0x400,'0x7'))
        r=memory[104];self.assertEqual((r['width'],r['height'],r['depth'],r['width_units']),(128,3,2,'bytes'))
        self.assertEqual((r['source']['device'],r['source']['host'],r['source']['array']),(0x500,0,'(nil)'))
        self.assertEqual((r['destination']['host'],r['destination']['device'],r['destination']['array']),(0x600,0,'(nil)'))
        self.assertEqual((memory[105]['node_handle'],memory[105]['executable']),('0x3','0xa'))
        r=memory[106];self.assertEqual((r['width'],r['width_units'],r['source']['array'],r['source']['device'],r['source']['pitch']),(5,'cuda_extent','0xb',0,0))
        dependencies={r['correlation']:r for r in rows if r['event']=='dependency_op'}
        self.assertEqual((dependencies[107]['event_handle'],dependencies[107]['stream'],dependencies[107]['flags']),('0xd','0x5',1))
        self.assertEqual((dependencies[108]['event_handle'],dependencies[108]['stream'],dependencies[108]['flags']),('0xd','0x6',2))
        graph=next(r for r in rows if r['event']=='graph_node')
        self.assertEqual((graph['api_correlation'],graph['api_domain'],graph['node']),(101,memory[101]['domain'],1003))
        failed=next(r for r in rows if r['event']=='callback_api' and r['correlation']==110)
        self.assertEqual(failed['return'],201)
        self.assertEqual((memory[111]['destination_address'],memory[111]['value'],memory[111]['element_bytes'],memory[111]['width_elements']),(0x900,0x12345678,4,123))
        self.assertEqual((memory[112]['destination_address'],memory[112]['value'],memory[112]['width_elements']),(0xa00,255,456))
        self.assertEqual((memory[113]['source']['device'],memory[113]['destination']['device'],memory[113]['source']['pitch'],memory[113]['destination']['pitch']),(0xc00,0xb00,128,64))
        fill=next(r for r in rows if r['event']=='gpu_memset')
        self.assertEqual((fill['bytes'],fill['value'],fill['graph_node']),(492,0x12345678,17))
        self.assertEqual(rows[-1]['event'],'runtime_api')
