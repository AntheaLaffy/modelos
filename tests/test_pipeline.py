"""Focused job-pipeline regressions; no guest or GPU is required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


class GuestFaultReview(unittest.TestCase):
    def test_fatal_after_ready_interrupts_blocked_client_and_reaps_children(self):
        script = r'''
import json, os, signal, sys, threading, time
from pathlib import Path
from eval.process import GuestFaultWatch, GuestFault, client_group
root=Path(sys.argv[1]); log=root/"eval-boot.log"
log.write_text("SERVE_READY port=8000\n")
watch=GuestFaultWatch(log).start()
def crash():
    time.sleep(.15)
    with log.open("a") as out: out.write("ROLE_RUNTIME_");out.flush()
    time.sleep(.15)
    with log.open("a") as out: out.write("ERROR stage=Step status=-5\n");out.flush()
thread=threading.Thread(target=crash);thread.start()
started=time.monotonic()
try:
    with client_group([sys.executable,"-c","import os,time;os.fork();time.sleep(60)"]) as client:
        pid=client.pid
        try: client.wait(timeout=60)
        except Exception: raise AssertionError("fatal cancellation entered an HTTP retry handler")
except GuestFault as error:
    assert "ROLE_RUNTIME_ERROR" in str(error), str(error)
else: raise AssertionError("fatal marker did not interrupt client")
finally: watch.close();thread.join()
assert time.monotonic()-started<5
try: os.killpg(pid,0)
except ProcessLookupError: pass
else: raise AssertionError("client descendants still running")
assert json.loads((root/"guest-fault.json").read_text())["marker"]=="ROLE_RUNTIME_ERROR"
'''
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-c", textwrap.dedent(script), folder], check=True, timeout=10)

    def test_observation_can_end_before_an_intentional_guest_halt(self):
        from eval.process import GuestFaultWatch
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"eval-boot.log";path.write_text("SERVE_READY port=8000\n")
            watch=GuestFaultWatch(path).start();watch.close()
            with path.open("a") as out:out.write("ROLE_EXCEPTION intentional NMI\n")
            self.assertFalse((path.parent/"guest-fault.json").exists())


class BuildReuseReview(unittest.TestCase):
    def test_source_inputs_and_outputs_determine_reuse_without_payload_reads(self):
        from eval.build import state, reusable, metadata
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);repo=root/'repo';repo.mkdir()
            subprocess.run(['git','init','-q',str(repo)],check=True)
            code=repo/'model.c';code.write_text('first')
            subprocess.run(['git','-C',str(repo),'add','model.c'],check=True)
            subprocess.run(['git','-C',str(repo),'-c','user.name=fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture'],check=True)
            bundle=root/'bundle';bundle.mkdir();payload=bundle/'weights.bin';payload.write_bytes(b'payload')
            external=root/'outside.bin';external.write_bytes(b'external')
            manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(payload=str(external))))
            (bundle/'tokenizer.json').write_text(json.dumps(dict(vocab={'\\u0000':0, 'x'*10000:1})))
            inputs=root/'inputs.json';inputs.write_text(json.dumps(dict(model=dict(directory=str(bundle)),manifest=str(manifest))))
            output=root/'kernel';output.write_bytes(b'compiled')
            linked=root/'linked';linked.mkdir();(linked/'constant.bin').write_bytes(b'linked')
            (bundle/'linked').symlink_to(linked,target_is_directory=True)
            (linked/'cycle').symlink_to(bundle,target_is_directory=True)
            catalog=root/'catalog.toml';catalog.write_text('name = "fixture"\n[serving]\nbatch = 1\n')
            original=state(repo,inputs,catalog=catalog)
            self.assertIn(str(linked/'constant.bin').replace(str(linked),str(bundle/'linked')), {row['path'] for row in original['inputs']})
            self.assertNotEqual(state(repo,inputs,linux_source=root/'linux-a'),state(repo,inputs,linux_source=root/'linux-b'))
            receipt=dict(pass_=True,reuse_state=original,reuse_outputs=[metadata(output)])
            self.assertTrue(reusable(receipt,state(repo,inputs,catalog=catalog)))
            catalog.write_text('name = "changed fixture"\n[serving]\nbatch = 2\n')
            self.assertFalse(reusable(receipt,state(repo,inputs,catalog=catalog)))
            receipt['reuse_state']=state(repo,inputs,catalog=catalog)
            external.write_bytes(b'changed external')
            self.assertFalse(reusable(receipt,state(repo,inputs,catalog=catalog)))
            receipt['reuse_state']=state(repo,inputs,catalog=catalog)
            code.write_text('changed source')
            self.assertFalse(reusable(receipt,state(repo,inputs,catalog=catalog)))
            receipt['reuse_state']=state(repo,inputs,catalog=catalog)
            self.assertTrue(reusable(receipt,state(repo,inputs,catalog=catalog)))
            output.unlink()
            self.assertFalse(reusable(receipt,state(repo,inputs,catalog=catalog)))

    def test_build_cli_cache_hit_never_acquires_memory_or_rewrites_receipt(self):
        import contextlib, io, runpy
        from eval.build import metadata
        from tools.paths import paths
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);inputs=root/'inputs.json';inputs.write_text('{}')
            output=root/'kernel';output.write_bytes(b'compiled')
            receipt=root/'build-done.json'
            receipt.write_text(json.dumps(dict(pass_=True,reuse_state={'unchanged':True},
                reuse_outputs=[metadata(output)],source_identity={'commit':'fixture'})))
            before=receipt.stat().st_mtime_ns
            stdout=io.StringIO()
            # The builder insists on this Workspace's one canonical build
            # directory, so the fixture's temporary directory is made to be
            # it rather than the rule being relaxed for the test.
            with patch.object(sys,'argv',['tools/build.py','--out',str(root),'--inputs',str(inputs)]),patch('tools.paths.paths',dict(paths, sources=root/'sources', build=root)),patch('os.sched_setaffinity'),patch('eval.build.state',return_value={'unchanged':True}),patch('tools.paths.build_locks',side_effect=AssertionError('cache hit acquired build ownership')),contextlib.redirect_stdout(stdout):
                with self.assertRaises(SystemExit) as exit:
                    runpy.run_module('tools.build',run_name='__main__')
            self.assertEqual(exit.exception.code,0)
            self.assertTrue(json.loads(stdout.getvalue())['build_reused'])
            self.assertEqual(receipt.stat().st_mtime_ns,before)

    def test_mechanism_build_options_distinguish_cached_roles(self):
        import contextlib, io, runpy
        from eval.build import metadata
        from tools.paths import paths
        from unittest.mock import patch
        cases = [([], []),
            (["--disable-copy-engines"], ["no-copy-engines"]),
            (["--disable-runlist-priority"], ["no-runlist-priority"]),
            (["--disable-compute-preemption"], ["no-compute-preemption"]), (["--disable-large-pages"], ["no-large-pages"]),
            (["--disable-copy-engines", "--disable-runlist-priority", "--disable-compute-preemption"],
             ["no-copy-engines", "no-runlist-priority", "no-compute-preemption"])]
        class NeedsBuild(Exception): pass
        for flags, features in cases:
            for same in [True, False]:
                with self.subTest(flags=flags, same=same), tempfile.TemporaryDirectory() as folder:
                    root=Path(folder); inputs=root/'inputs.json'; inputs.write_text('{}')
                    output=root/'kernel'; output.write_bytes(b'compiled')
                    prior_features=features if same else ([] if features else ['no-copy-engines'])
                    receipt=root/'build-done.json'
                    receipt.write_text(json.dumps(dict(pass_=True,reuse_state={'unchanged':True},
                        reuse_outputs=[metadata(output)],runtime={'cargo_features':prior_features})))
                    before=receipt.read_bytes()
                    stdout=io.StringIO()
                    with patch.object(sys,'argv',['tools/build.py','--out',str(root),'--inputs',str(inputs),*flags]), \
                        patch('tools.paths.paths',dict(paths, sources=root/'sources', build=root)), \
                        patch('eval.build.state',return_value={'unchanged':True}), \
                        patch('tools.paths.build_locks',side_effect=NeedsBuild) as locks, \
                        contextlib.redirect_stdout(stdout):
                        if same:
                            with self.assertRaises(SystemExit) as exit:
                                runpy.run_module('tools.build',run_name='__main__')
                            self.assertEqual(exit.exception.code,0)
                            self.assertTrue(json.loads(stdout.getvalue())['build_reused'])
                            locks.assert_not_called()
                        else:
                            with self.assertRaises(NeedsBuild):
                                runpy.run_module('tools.build',run_name='__main__')
                            locks.assert_called_once()
                    self.assertEqual(receipt.read_bytes(),before)

    def test_build_dry_run_records_the_same_mechanism_features_as_its_command(self):
        import contextlib, io
        from tools import build
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); inputs=root/'inputs.json'; inputs.write_text('{}')
            flags=['--disable-large-pages','--disable-copy-engines','--disable-runlist-priority','--disable-compute-preemption']
            features=['no-large-pages','no-copy-engines','no-runlist-priority','no-compute-preemption']
            stdout=io.StringIO()
            with patch.object(sys,'argv',['tools/build.py','--out',str(root),'--inputs',str(inputs),'--dry-run',*flags]), \
                patch.object(build,'paths',dict(build.paths,build=root)), \
                patch.object(build,'build_locks',return_value=contextlib.nullcontext()), \
                patch.object(build,'native_images',return_value=([{'disk':'existing-model.raw'}],None,None)), \
                patch.object(build,'graph_images',return_value=[]), \
                patch.object(build.subprocess,'run',side_effect=AssertionError('dry run compiled')), \
                contextlib.redirect_stdout(stdout):
                build.main()
            row=json.loads(stdout.getvalue())
            self.assertEqual(row['cargo_features'],features)
            at=row['command'].index('--features')
            self.assertEqual(row['command'][at+1],','.join(features))
            self.assertEqual(row['output'],str(root))
            self.assertEqual(row['models'],['existing-model.raw'])

    def test_role_build_respects_cargo_job_limit(self):
        from tools import build
        from unittest.mock import patch
        for setting, expected in [(None, '4'), ('2', '2')]:
            with self.subTest(setting=setting), patch.dict(os.environ):
                if setting is None:
                    os.environ.pop('CARGO_BUILD_JOBS', None)
                else:
                    os.environ['CARGO_BUILD_JOBS'] = setting
                command = build.commands(Path('/unused'), ['no-copy-engines'])
                self.assertIn('--jobs='+expected, command)
                self.assertEqual(sum(arg.startswith('--jobs') for arg in command), 1)
                self.assertEqual(command[command.index('--features')+1], 'no-copy-engines')

    def test_stock_boot_payload_preserves_explicit_kernel_arguments(self):
        from eval import stock
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'local-read-inputs.json').write_text(json.dumps(dict(
                roots=[dict(source=str(stock.paths['stock_root'].resolve()),local=str(root/'local-root'))],
                workspace=str(root/'workspace'))))
            default=stock.payload(root)
            polling=stock.payload(root,kernel_args=['idle=poll'])
            at=default.index('-append')+1
            self.assertEqual(polling[:at],default[:at])
            self.assertEqual(polling[at+1:],default[at+1:])
            self.assertEqual(polling[at].split(),default[at].split()+['idle=poll'])

    def test_baseline_submission_does_not_read_a_modelos_build(self):
        from eval import job
        from eval.build import needs_modelos
        from unittest.mock import patch
        self.assertFalse(needs_modelos('perf',dict(engine='sglang-stock')))
        self.assertFalse(needs_modelos('gpu',dict(strata_baseline={})))
        self.assertTrue(needs_modelos('perf',dict(engine='modelos')))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);jobs=root/'jobs';jobs.mkdir();snapshots=root/'snapshots';snapshots.mkdir()
            references=root/'references';references.mkdir();(references/'text-reference.json').write_text('{}')
            config=root/'config.json';config.write_text(json.dumps(dict(engine='sglang-stock',corpus='prepared')))
            captured={}
            def client(target):
                (target/'loadgen').write_bytes(b'client')
            def queued(target,inputs,*args):captured.update(inputs);return 0
            with patch.object(job,'BASE',jobs),patch.object(job,'DISK_BASE',snapshots),patch.object(job,'require_disk_headroom'),patch.object(job,'STOP',root/'no-stop'),patch.dict(job.paths,references=references),patch('tools.host_client.build',side_effect=client),patch.object(job,'freeze_perf',side_effect=lambda c,*args:c),patch.object(job,'enqueue',side_effect=queued):
                self.assertEqual(job.prepare_submission(jobs/'baseline','perf',config=config,build_dir=root/'nonexistent-modelos-build'),0)
            self.assertEqual(captured['build'],{})
            self.assertFalse((jobs/'baseline'/'bzImage').exists())
            self.assertFalse(captured['uefi'])


class MemoryReservationReview(unittest.TestCase):
    def test_source_capture_guest_and_supervisor_share_declared_ram(self):
        from contextlib import contextmanager, nullcontext
        from unittest.mock import patch
        from eval import job, memory
        from eval.strata import capture
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);output=root/'job';output.mkdir();storage=root/'inputs';storage.mkdir()
            build=root/'build';build.mkdir()
            prompt=root/'prompt';prompt.write_text('[1]')
            model=root/'model.json';model.write_text('{}')
            spec=dict(context=262144,slot_context=262144,memory_mib=49152,
                      engine=str(root/'engine'),recorder=str(root/'observer'),prompt_ids=str(prompt))
            config=dict(offload_oracle=dict(capture=spec,disk=str(root/'disk')))
            config_file=root/'config.json';config_file.write_text(json.dumps(config))
            (output/'submission.json').write_text(json.dumps(dict(suite='gpu',config=str(config_file))))
            actual={}
            @contextmanager
            def launched(payload,target,**options):
                actual.update(options)
                (target/'COMPLETE').write_text('closed\n')
                yield None
            def bounded(target,command,**limits):
                actual.update(limits)
                frozen=dict(capture=capture.freeze(spec,storage),disk=str(root/'disk'))
                receipt=capture.execute(target,frozen)
                (target/'worker-done.json').write_text(json.dumps(receipt))
                return 0,{}
            with patch.dict(capture.paths,build=build,gpu_lock=root/'gpu.lock',offload_model_config=model), \
                 patch.object(capture,'build_locks',return_value=nullcontext()), \
                 patch.object(capture,'launch',side_effect=launched), \
                 patch.object(memory,'supervise',side_effect=bounded), \
                 patch.object(job,'DISK_BASE',storage):
                self.assertEqual(job.supervise(output),0)
            self.assertEqual(actual['role_memory_mib'],49152)
            self.assertEqual(actual['budget_mib'],actual["role_memory_mib"]+job.HOST_ALLOWANCE_MIB)
            self.assertEqual(json.loads((output/'done.json').read_text())['memory']['guest_memory_mib'],
                             actual['role_memory_mib'])

    def test_fitting_reservations_overlap_and_over_budget_waits_for_release(self):
        from eval import memory
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);lock=root/'lock'
            script="""
import sys
from pathlib import Path
from eval import memory
memory.LOCK=Path(sys.argv[1]);memory.host_memory=lambda:(64<<30,64<<30)
with memory.Admission(int(sys.argv[2]),'child'):
 print('admitted',flush=True);sys.stdin.read()
"""
            children=[]
            with patch.object(memory,'LOCK',lock),patch.object(memory,'host_memory',return_value=(64<<30,64<<30)):
                parent=memory.Admission(32768,'guest').acquire()
                try:
                    child=subprocess.Popen([sys.executable,'-c',script,str(lock),'4096'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
                    children.append(child)
                    import select
                    self.assertTrue(select.select([child.stdout],[],[],3)[0], 'fitting build serialized behind guest')
                    self.assertEqual(child.stdout.readline(),b'admitted\n')
                    blocked=subprocess.Popen([sys.executable,'-c',script,str(lock),'32768'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
                    children.append(blocked)
                    self.assertFalse(select.select([blocked.stdout],[],[],.2)[0], 'unpopulated budgets overcommitted')
                    parent.release()
                    self.assertTrue(select.select([blocked.stdout],[],[],3)[0])
                    self.assertEqual(blocked.stdout.readline(),b'admitted\n')
                finally:
                    parent.release()
                    for child in children:child.communicate(timeout=5)

    def test_crashed_reservation_is_reaped_without_a_timeout(self):
        from eval import memory
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            lock=Path(folder)/'lock'
            script="""
import os,sys
from pathlib import Path
from eval import memory
memory.LOCK=Path(sys.argv[1]);memory.host_memory=lambda:(64<<30,64<<30)
memory.Admission(40960,'crashed').acquire();os._exit(0)
"""
            subprocess.run([sys.executable,'-c',script,str(lock)],check=True,timeout=5)
            with patch.object(memory,'LOCK',lock),patch.object(memory,'host_memory',return_value=(64<<30,64<<30)):
                with memory.Admission(40960,'replacement') as admission:
                    ledger=json.loads(Path(admission.record['ledger']).read_text())
                    self.assertEqual([row['kind'] for row in ledger['entries']],['replacement'])

    def test_ancestor_and_nested_lease_do_not_credit_the_same_pages_twice(self):
        from eval import memory
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(memory,'LOCK',Path(folder)/'lock'),patch.object(memory,'host_memory',return_value=(64<<30,64<<30)):
                with memory.Admission(1024,'outer') as outer, memory.Admission(1024,'inner') as inner:
                    self.assertEqual(inner.record['reserved_bytes'],2048*memory.MIB)
                    self.assertLessEqual(inner.record['capacity_bytes'],outer.record['capacity_bytes'])
                    self.assertEqual(len(inner.fds),2)
