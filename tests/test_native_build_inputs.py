"""Selected Image metadata, not a compiled default, owns build text inputs."""
from pathlib import Path
import json,tempfile,unittest
from serve.image.model_disk import tokenizer_input,text_inputs,reference_input

class BuildTextInputs(unittest.TestCase):
    def test_codec_is_selected_from_the_actual_default_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);codec=root/'tokenizer.json';codec.write_bytes(b'actual-codec')
            row=dict(model={},manifest=dict(checkpoint=dict(path=str(root/'arbitrary.safetensors')),catalog=dict(name='other-model')))
            self.assertEqual(tokenizer_input(row),codec)
            self.assertEqual(text_inputs([row],codec)[0]['catalog']['name'],'other-model')
            explicit=root/'explicit.json';explicit.write_bytes(b'different')
            row['model']['tokenizer']=str(explicit)
            self.assertEqual(tokenizer_input(row),explicit)
            with self.assertRaisesRegex(ValueError,'differs'):text_inputs([row],codec)
            row=dict(model={},manifest={})
            with self.assertRaisesRegex(ValueError,'explicit'):tokenizer_input(row)

    def test_reference_has_no_implicit_model_and_keeps_original_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'original.json';row=dict(input_ids=[9,0],output_ids=[7,11])
            path.write_text(json.dumps([row]))
            selected,data=reference_input(dict(text_reference=str(path)))
            self.assertEqual((selected,data),(path,row))
            with self.assertRaisesRegex(ValueError,'must name'):reference_input({})
            path.write_text(json.dumps([dict(row,output_ids=[-1])]))
            with self.assertRaisesRegex(ValueError,'token arrays'):reference_input(dict(text_reference=str(path)))
