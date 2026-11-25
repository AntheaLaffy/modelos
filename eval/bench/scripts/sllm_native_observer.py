"""Ray worker hook: forward actual text callbacks; keep native scheduling."""
import json
from pathlib import Path
from sllm_runtime import transformers_imports


def install():
    transformers_imports()
    from sllm.backends.transformers_backend import TransformersBackend, InferenceStatus
    from transformers import TextStreamer
    original = TransformersBackend.generate

    def generate(self, request_data=None):
        path = (request_data or {}).get('_bench_stream_file')
        if not path:
            return original(self, request_data)
        previous = self.inf_status
        with Path(path).open('a', buffering=1) as output:
            class Text(TextStreamer):
                def on_finalized_text(self, text, stream_end=False):
                    if text:
                        output.write(json.dumps({'text': text}) + '\n')

            text = Text(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

            class Status(InferenceStatus):
                def put(self, value):
                    super().put(value)
                    text.put(value)

                def end(self):
                    super().end()
                    text.end()

            self.inf_status = Status(self.status)
            try:
                return original(self, request_data)
            finally:
                self.inf_status = previous

    TransformersBackend.generate = generate
