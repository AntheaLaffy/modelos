"""The focused graph check retains original functional and reference inputs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import boot


class GraphPrefill(unittest.TestCase):
    def test_original_wide_request_keeps_every_input_and_reference_token(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            disk=root/'boot.raw'
            disk.write_bytes(bytes(512)+b'EFI PART'+bytes(504))
            kernel=root/'kernel'
            kernel.write_bytes(b'boot fixture')
            (root/'build-done.json').write_text(json.dumps(dict(pass_=True,boot_format='uefi-gpt',
                disk=str(disk),kernel=str(kernel),required_memory_mib=32768)))
            source=dict(input_ids=list(range(34291)),output_ids=list(range(64)))
            reference=root/'request.json'
            reference.write_text(json.dumps(source))
            functional=root/'functional.json'
            functional.write_text(json.dumps(dict(case_id='agent-turn',
                input_ids=source['input_ids'],output_tokens=75)))
            with patch.dict(boot.paths,build=root):
                selected=boot.inputs('graph-prefill',reference=reference)
                default=boot.inputs('graph-prefill')
                recorded=boot.inputs('graph-prefill',request_file=functional,reference=reference)
            request=selected['flash_request']
            self.assertEqual(request['prompt'],source['input_ids'])
            self.assertEqual(request['reference'],source['output_ids'])
            self.assertEqual(request['budget'],64)
            self.assertEqual(request['reference_path'],str(reference))
            self.assertEqual(selected['profile'],'offload')
            self.assertNotIn('native_request',selected)
            self.assertNotIn('flash_placement',selected)
            self.assertEqual(default['flash_request'],boot.MODES['graph-prefill']['flash_request'])
            request=recorded['flash_request']
            self.assertEqual(request['prompt'],source['input_ids'])
            self.assertEqual(request['budget'],75)
            self.assertEqual(request['request_path'],str(functional))
            self.assertEqual(request['case_id'],'agent-turn')
            self.assertNotIn('reference',request)
            self.assertNotIn('reference_path',request)


if __name__=='__main__':
    unittest.main()
