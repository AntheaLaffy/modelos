"""Preserve the recorded Qwen prompt at the native chat API boundary."""
from functools import wraps

# Existing eval/traces/sharegpt.py framing, already present in RQ1's JSONL.
HEAD = '<|im_start|>user\n'
TAIL = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


class RecordedPromptTokenizer:
    """Delegate tokenization; avoid wrapping an already rendered RQ1 turn."""
    def __init__(self, tokenizer):
        self.original = tokenizer

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *args, **kwargs):
        return self.original(*args, **kwargs)

    def apply_chat_template(self, messages, *args, **kwargs):
        if kwargs.get('tokenize') is False and len(messages) == 1:
            message = messages[0]
            text = message.get('content')
            if (message.get('role') == 'user' and isinstance(text, str)
                    and text.startswith(HEAD) and text.endswith(TAIL)):
                return text
        return self.original.apply_chat_template(messages, *args, **kwargs)


def install():
    # Same live callback observer and original native backend/policy.
    from sllm_native_observer import install as observe
    observe()
    from sllm.backends.transformers_backend import TransformersBackend
    initialize = TransformersBackend.init_backend

    @wraps(initialize)
    def init_backend(self):
        result = initialize(self)
        if self.tokenizer is not None and not isinstance(self.tokenizer, RecordedPromptTokenizer):
            self.tokenizer = RecordedPromptTokenizer(self.tokenizer)
        return result

    TransformersBackend.init_backend = init_backend
