# SPDX-License-Identifier: MIT
"""Failure-path monitor/debugger ownership; no actual VM or GPU."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from eval.observe_failure import observe


class FailureObservationTests(unittest.TestCase):
    def run_case(self, running, debugger_error=None, monitor_error=False):
        calls = []
        class Monitor:
            def qmp(self, command, arguments=None):
                calls.append((command, arguments))
                if monitor_error:
                    raise OSError('original monitor unavailable')
                if command == 'query-status':
                    return dict(running=running)
                if command == 'query-pci':
                    return [dict(id=dict(vendor=0x10de), regions=[dict(bar=0, type='memory', size=0x4000000, address=0x80000000)])]
                return {}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'inputs.json').write_text(json.dumps(dict(build={}, native_request=dict(image_key=4))))
            with patch('eval.observe_failure.subprocess.run', side_effect=debugger_error,
                       return_value=subprocess.CompletedProcess(['gdb'], 0)) as run:
                receipt = observe(Monitor(), root, Path('/canonical/vmlinux'), ValueError('named refusal'))
            self.assertEqual(receipt['original_error'], "ValueError('named refusal')")
            self.assertEqual(json.loads((root/'boot-failure-observation/result.json').read_text()), receipt)
            if monitor_error:
                self.assertFalse(receipt['observed'])
                self.assertIn('monitor unavailable', receipt['error'])
                run.assert_not_called()
            else:
                script = (root/'boot-failure-observation/observe.gdb').read_text()
                self.assertIn('thread apply all bt 12', script)
                self.assertIn('observe_native_failure_gdb.py', script)
                self.assertIn('detach\nquit', script)
                self.assertTrue(any(c == 'human-monitor-command' and 'gdbserver unix:' in a['command-line'] for c,a in calls))
                self.assertEqual(any(c == 'cont' for c,_ in calls), running)
                self.assertEqual(receipt['observed'], debugger_error is None)
            return receipt

    def test_reads_the_same_guest_and_resumes_after_debugger_timeout(self):
        self.run_case(True)
        receipt = self.run_case(True, subprocess.TimeoutExpired(['gdb'], 20))
        self.assertIn('TimeoutExpired', receipt['error'])

    def test_does_not_resume_an_already_paused_or_unavailable_guest(self):
        self.run_case(False)
        self.run_case(False, monitor_error=True)

    def test_controller_observes_before_guest_exit_and_keeps_the_original_error(self):
        from contextlib import contextmanager
        from eval import job
        events = []
        @contextmanager
        def launch(*args, **kwargs):
            events.append('guest entered')
            try:
                yield object()
            finally:
                events.append('guest exited')
        def observer(*args):
            events.append('observed same guest')
            raise OSError('observer unavailable')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'inputs.json').write_text(json.dumps(dict(suite='boot', boundary='fixture',
                mode='native-request', observe_owner=True, gpu=True, role_memory_mib=32768,
                build=dict(kernel='/canonical/build/arch/x86/boot/bzImage', disk='/sole/image.raw'))))
            with patch.object(job, 'BASE', root), \
                 patch.object(job, 'record', return_value=dict(pass_=False)), \
                 patch('signal.signal'), \
                 patch('eval.guest.launch', launch), \
                 patch('eval.boot.run', side_effect=ValueError('original boot refusal')), \
                 patch('eval.observe_failure.observe', side_effect=observer), \
                 patch.object(job.subprocess, 'run', return_value=subprocess.CompletedProcess(['nm'], 0)):
                self.assertEqual(job._run(root), 1)
            receipt = json.loads((root/'done.json').read_text())
            self.assertEqual(receipt['error'], "ValueError('original boot refusal')")
            self.assertIn('observer unavailable', receipt['boot_failure_observation']['error'])
        self.assertEqual(events, ['guest entered', 'observed same guest', 'guest exited'])


class IdleNativeObservationTests(unittest.TestCase):
    def test_idle_program_and_empty_ring_are_retained_independently(self):
        self.observe_idle_metadata()

    def test_connection_vec_casts_the_allocator_byte_pointer_before_indexing(self):
        self.observe_idle_metadata(server=True)

    def test_flash_refusal_preserves_its_frontier_without_a_qwen_cast(self):
        self.observe_idle_metadata(runtime='flash')

    def test_unknown_runtime_keeps_generic_evidence_without_guessing_a_layout(self):
        self.observe_idle_metadata(runtime='unknown')

    def observe_idle_metadata(self, server=False, runtime='qwen'):
        # Model only the DWARF reads available to the original observer. No
        # inferior execution or hardware is simulated by these metadata values.
        import importlib.util
        import types
        class GdbError(Exception): pass
        class Value(dict):
            def __init__(self, *args, address=0, number=0, **kwargs):
                super().__init__(*args, **kwargs)
                self.address, self.number = address, number
                self.type = types.SimpleNamespace(strip_typedefs=lambda: self.type,
                    code=6, sizeof=0, fields=lambda: [])
            def __getitem__(self, key):
                if key not in self: raise GdbError('No member '+str(key))
                return super().__getitem__(key)
            def __int__(self): return self.number
            def cast(self, kind): return self
            def dereference(self): return self
        idle = Value(address=23)
        model = Value(current=idle, address=19)
        slot = Value(state=Value(Native=Value(__0=model)), address=17)
        if runtime == 'flash':
            frontier = Value(number=33644); frontier.type.code=3
            count = Value(number=33645); count.type.code=3
            requests=Value({0:Value(Some=Value(__0=Value(frontier=frontier,count=count)))})
            requests.type.code=7; requests.type.range=lambda:(0,0)
            slot=Value(requests=requests,program=Value({'None':Value()}),address=17)
        typename = dict(qwen='modelos_models::qwen3::execution::runtime::RuntimeSlot',
            flash='modelos_models::flash::runtime::FlashSlot',
            unknown='future_models::Runtime')[runtime]
        vtable=Value({3:Value(number=4096)},number=8192)
        instance = Value(engine=Value(native=Value(Some=Value(__0=Value(
            port=Value(pointer=slot,vtable=vtable))))),image=Value(bounds=Value()),
            requests=Value(length=0),generations=Value(length=0))
        instance.address = instance
        entry = Value(image=1, ready=True, id=3, instance=instance, next=0, number=7)
        data, head = Value(address=29), Value(address=31)
        symbols = {'modelos_core::engine::owner::registry::HEAD': entry,
            'modelos_core::log::ring::DATA': data, 'modelos_core::log::ring::HEAD': head}
        reads = []
        def read(address, count):
            self.assertGreater(count, 0)
            reads.append((address,count))
            return bytes(count)
        connection_kind = types.SimpleNamespace(pointer=lambda:'original Connection *',
            sizeof=8, fields=lambda:[])
        phase = Value(number=3); phase.type.code=3
        connection = Value(used=True, phase=phase)
        class BytePointer(Value):
            def __getitem__(self, index): return 0  # allocator's u8, not a Connection
            def cast(self, kind):
                self_test.assertEqual(kind,'original Connection *')
                return TypedPointer(number=self.number)
        class TypedPointer(Value):
            def __getitem__(self, index):
                self_test.assertEqual(index,0)
                return connection
        self_test = self
        byte_pointer = BytePointer(number=4096); byte_pointer.type.code=1
        def wrapper(**members):
            value=Value(**members)
            value.type.fields=lambda:[types.SimpleNamespace(name=name) for name in members]
            return value
        capacity=Value(number=2048);capacity.type.code=3
        def vec(data,count):return Value(buf=wrapper(inner=wrapper(capacity=capacity,ptr=data)),len=count)
        connection['have'] = 2048
        connection['input'] = vec(byte_pointer,2048)
        connection['unsent'] = vec(byte_pointer,12)
        live=Value(connections=vec(byte_pointer,1),session=171)
        frame=types.SimpleNamespace(name=lambda:'modelos_core::server::stage::pass_once',
            read_var=lambda name:live)
        def lookup_type(name):
            if name=='modelos_core::server::stage::Connection':
                return connection_kind
            if 'RuntimeSlot' in name or 'FlashSlot' in name:
                self.assertEqual(name,typename,'only the actual Runtime may be cast')
                self.assertNotEqual(runtime,'unknown','unknown runtimes are not cast')
            return types.SimpleNamespace(pointer=lambda:None)
        concrete=types.SimpleNamespace(name=typename)
        concrete.strip_typedefs=lambda:concrete
        receiver=types.SimpleNamespace(code=1,target=lambda:concrete)
        receiver.strip_typedefs=lambda:receiver
        method=types.SimpleNamespace(print_name='runtime::{impl#7}::activation_id',
            type=types.SimpleNamespace(fields=lambda:[types.SimpleNamespace(type=receiver)]))
        fake = types.SimpleNamespace(error=GdbError, execute=lambda *a,**k:None,
            selected_inferior=lambda:types.SimpleNamespace(read_memory=read),
            lookup_global_symbol=lambda name:types.SimpleNamespace(value=lambda:symbols[name]),
            lookup_type=lookup_type,
            block_for_pc=lambda address:types.SimpleNamespace(function=method),
            newest_frame=lambda:frame if server else None, TYPE_CODE_PTR=1, TYPE_CODE_REF=2,
            TYPE_CODE_INT=3, TYPE_CODE_BOOL=4, TYPE_CODE_ENUM=5, TYPE_CODE_ARRAY=7,
            TYPE_CODE_STRUCT=6, TYPE_CODE_UNION=8)
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules', {'gdb':fake}):
            root=Path(folder)
            (root/'inputs.json').write_text(json.dumps(dict(repository=str(Path(__file__).resolve().parents[1]),
                image_key=1, bar0=0, build=dict(bringup_component=dict(native_context=dict(
                    token=1, error_physical=0, error_bytes=4))))))
            path=Path(__file__).with_name('observe_native_failure_gdb.py')
            spec=importlib.util.spec_from_file_location('idle_failure_observer_fixture',path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.observe(root)
            result=json.loads((root/'native.json').read_text())
            self.assertEqual(result['observed'],runtime!='unknown',result)
            if runtime=='unknown':
                self.assertIn('Unsupported retained Runtime',result['native_error'])
                self.assertNotIn('native',result)
                self.assertIn('Unsupported retained Runtime',result['owners'][0]['model_error'])
            else:
                self.assertFalse(result['native']['program_present'])
                self.assertEqual(result['native']['instance'],3)
                self.assertNotIn('native_error',result)
                if runtime=='flash':
                    self.assertEqual(result['native']['runtime']['kind'],'flash')
                    self.assertEqual(result['native']['requests'][0]['frontier']['value'],33644)
                    self.assertEqual(result['native']['requests'][0]['count']['value'],33645)
                    self.assertEqual(result['owners'][0]['flash']['requests'][0]['frontier']['value'],33644)
                    self.assertNotIn('model',result['owners'][0])
                else:
                    self.assertEqual(result['native']['native_cpu'],19)
            self.assertEqual(result['ring']['bytes'],0)
            self.assertEqual((root/'native-ring.log').read_bytes(),b'')
            self.assertTrue(reads)
            # A missing server frame or partial owner metadata must not erase
            # the independent idle-model and channel observations.
            if server:
                self.assertNotIn('server_error',result)
                self.assertEqual(result['server']['connections'][0]['phase']['value'],3)
                self.assertEqual(result['server']['raw']['cpu'],4096)
                self.assertEqual((root/'connections.bin').stat().st_size,8)
                self.assertEqual((root/'connection-input-prefixes.bin').stat().st_size,2048)
                self.assertEqual(result['server']['connections'][0]['input_prefix'],
                    dict(offset=0, bytes=2048, buffered=2048))
                self.assertEqual(result['server']['connections'][0]['pending_output'],12)
            else:
                self.assertIn('server_error',result)
            self.assertIn('channels',result)
