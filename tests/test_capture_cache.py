"""Raw source-cache observation, with no GPU instructions or executable fixtures."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
import unittest
from serve.kernels.capture_cache import Collector,identity,COMPILER_CACHE_NAMES


class CacheObservation(unittest.TestCase):
    def test_default_roots_cover_the_actual_producer_aot_cache(self):
        import re
        log=Path('/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7/guest/eval-boot.log')
        if not log.is_file():self.skipTest('original vLLM r7 producer log required')
        matches=re.findall(r'(?:Using cache directory:|saved AOT compiled function to) (/tmp/baseline-home/\.cache/[^\s]+)',log.read_text())
        self.assertTrue(matches)
        roots=[Path('/tmp/baseline-home/.cache')/name for name in COMPILER_CACHE_NAMES]
        for source in matches:
            self.assertTrue(any(root in Path(source).parents or root==Path(source) for root in roots),source)

    def test_prepared_host_observer_carries_exact_collector_and_input_digests(self):
        import importlib
        sdk=Path('/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13')
        if not (sdk/'include/cupti.h').is_file():self.skipTest('original CUDA13 host SDK needed')
        builder=importlib.import_module('serve.gpu-native.matmul_inventory')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'observer'
            result=builder.prepare(output,sdk)
            self.assertEqual(len(result['source_sha256']),5)
            for name,path in result['sources'].items():
                self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),result['source_sha256'][name])
            self.assertEqual((output/'capture_cache.py').read_bytes(),Path(result['sources']['serve/kernels/capture_cache.py']).read_bytes())
            self.assertEqual(hashlib.sha256((output/'capture.so').read_bytes()).hexdigest(),result['library']['sha256'])

    def test_optional_collector_wrapper_in_the_existing_stock_base(self):
        base=Path('/workspaces/modelos/baselines/stock-root')
        if os.geteuid()!=0 or not (base/'usr/bin/python3').is_file():
            self.skipTest('root and existing stock base required')
        root=Path(__file__).resolve().parents[1]
        wrapper=(root/'bench/scripts/vllm-8b-capture.sh').read_text()
        with tempfile.TemporaryDirectory(prefix='capture-cache-wrapper-',dir=base/'tmp') as folder:
            host=Path(folder);guest=Path('/')/host.relative_to(base)
            # An unbooted chroot has no devtmpfs /dev/null. Supply an empty
            # regular stdin fixture; the real booted guest uses /dev/null.
            (host/'empty-stdin').write_bytes(b'')
            test_wrapper=wrapper.replace('< /dev/null &','< "$capture_job_dir/empty-stdin" &')
            # Pure CPU metadata fixture. Parent waits for its child without
            # sleeping or polling; no server/GPU/second boot base involved.
            (host/'collector.py').write_text('import json,os,sys\nfrom pathlib import Path\nPath(sys.argv[1]).mkdir()\nPath(sys.argv[1],"args.json").write_text(json.dumps([sys.argv[2],str(os.getppid())]))\n')
            (host/'baseline.sh').write_text('exec python3 - <<\'CPU\'\nimport os\nos.waitpid(-1,0)\nprint("baseline-started")\nCPU\n')
            cfg=dict(library='',baseline_script=str(guest/'baseline.sh'),cache_collector=str(guest/'collector.py'))
            (host/'inputs.json').write_text(json.dumps(dict(perf=dict(timeline_capture=cfg))))
            env={**os.environ,'PATH':'/usr/bin:/bin'};env.pop('LD_PRELOAD',None)
            p=subprocess.run([shutil.which('chroot'),str(base),'/bin/bash','-c',test_wrapper,str(guest/'guest.sh')],env=env,capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(p.stdout.strip(),'baseline-started')
            self.assertTrue((host/'compiler-cache/args.json').is_file(),(host/'compiler-cache-monitor.log').read_text())
            args=json.loads((host/'compiler-cache/args.json').read_text())
            self.assertEqual(args[0],args[1])

    def test_preserves_versions_deduplicates_and_never_follows_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'cache';source.mkdir()
            original=b'original producer metadata, no device instructions\n'
            (source/'source.txt').write_bytes(original)
            (source/'same.txt').write_bytes(original)
            outside=root/'outside';outside.write_bytes(b'not compiler data')
            (source/'link').symlink_to(outside)
            collector=Collector([source],root/'capture')
            collector.snapshot();collector.snapshot()
            self.assertEqual(collector.counts['artifact'],2)
            self.assertEqual(collector.counts['skipped_nonregular'],1)
            self.assertEqual(collector.used,len(original))
            changed=b'a later original compiler metadata version\n'
            (source/'source.txt').write_bytes(changed);collector.snapshot()
            self.assertEqual(collector.counts['artifact'],3)
            blobs=list(collector.objects.glob('*.blob'));self.assertEqual(len(blobs),2)
            self.assertEqual({p.read_bytes() for p in blobs},{original,changed})
            for p in blobs:self.assertEqual(p.stem,hashlib.sha256(p.read_bytes()).hexdigest())
            records=[json.loads(s) for s in (root/'capture/manifest.jsonl').read_text().splitlines()]
            self.assertFalse([r for r in records if r['event']=='error'])
            self.assertFalse(collector.summary('test')['complete_inventory'])
            self.assertEqual(outside.read_bytes(),b'not compiler data')

    def test_caps_and_separate_capture_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'cache';source.mkdir()
            (source/'large').write_bytes(b'123456789')
            (source/'small').write_bytes(b'1234')
            collector=Collector([source],root/'capture',budget=3,max_file=8)
            collector.snapshot();collector.snapshot()
            self.assertEqual(collector.counts['skipped_size'],1)
            self.assertEqual(collector.counts['skipped_budget'],1)
            self.assertEqual(list(collector.objects.glob('*.blob')),[])
            with self.assertRaises(ValueError):Collector([source],source/'capture')
            with self.assertRaises(ValueError):Collector([source],source)
        self.assertIsNotNone(identity(os.getpid()))
        self.assertIsNone(identity(999999999))
