"""Failed source activation keeps the exact backend reply and posted operation."""
import ast
import json
from pathlib import Path
import tempfile
import time
import types
import unittest


class NativeActivationReceipts(unittest.TestCase):
    def test_actual_capability_preserves_the_first_failed_retained_operation(self):
        source=ast.parse(Path('tests/owner.py').read_text())
        function=next(node for node in source.body if isinstance(node,ast.FunctionDef) and node.name=='multi_image_smoke')
        body='{"operation":1,"image":3,"instance":2,"state":"failed","status":-5,"retained_instance":true}'
        class Response:
            def __init__(self,value,status=200):
                self.status_code=status;self.ok=status<400
                self.text=value if isinstance(value,str) else json.dumps(value)
            def raise_for_status(self):
                if not self.ok:raise RuntimeError('backend 503')
            def json(self):return json.loads(self.text)
        def request(method,url,**kwargs):
            self.assertEqual(kwargs,dict(timeout=30,data=b''))
            if url.endswith('/stats'):return Response(dict(instance_profiles=[dict(image=1,instance=1)]))
            if url.endswith('/native-images'):return Response(dict(native_sources=[
                dict(device=1,source=5,bytes=1381466112),dict(device=2,source=6,bytes=16453160960)]))
            if url.endswith('/copies/retain/6'):return Response(dict(operation=1,state='loading',source=6))
            self.assertTrue(url.endswith('/loads/1'));return Response(body,503)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'start.json').write_text(json.dumps(dict(base='http://guest')))
            env=dict(time=time,json=json,Path=Path,requests=types.SimpleNamespace(request=request))
            exec(compile(ast.Module(body=[function],type_ignores=[]),'actual-owner','exec'),env)
            cfg=dict(multi_image_smoke=dict(image=1,model='Qwen3-0.6B',copies=3,images=[
                dict(image=1,model='Qwen3-0.6B'),dict(image=3,model='Qwen3-8B',device=2),
                dict(image=1,model='Qwen3-0.6B',device=1)]))
            with self.assertRaisesRegex(RuntimeError,'backend 503'):env['multi_image_smoke'](root,cfg)
            errors=[json.loads(line) for line in (root/'control-errors.jsonl').read_text().splitlines()]
            self.assertEqual(len(errors),1)
            self.assertEqual((errors[0]['method'],errors[0]['path'],errors[0]['status'],errors[0]['body']),
                             ('GET','/modelos/control/loads/1',503,body))
            self.assertGreater(errors[0]['observed_ns'],0)
            progress=json.loads((root/'multi-image-progress.json').read_text())
            self.assertEqual(progress['activation_operations'],[dict(posted=dict(operation=1,state='loading',source=6))])
            self.assertEqual(progress['traffic'],[])


if __name__=='__main__':unittest.main()
