"""Unmodified original-worker attention APIs for a bounded CUDA diagnostic.

This is neither a serving implementation nor a baseline configuration change.
The production source Ops still run; their attention output is compared and
replaced before the next Op to test the numerical-composition hypothesis.
"""

import hashlib
import inspect
import math
from pathlib import Path


class Attention:
    def __init__(self):
        import flashinfer
        import torch

        self.torch = torch
        self.workspace = torch.empty((512 << 20,), dtype=torch.uint8, device="cuda")
        self.prefill = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            self.workspace, "NHD", backend="auto"
        )
        self.decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self.workspace, "NHD", backend="fa2", use_tensor_cores=False
        )
        # The pinned SGLang Qwen path uses a 512MiB workspace, ragged causal
        # prefill without a prefix, and non-TC decode for BF16 GQA=2.
        paths = {
            Path(inspect.getfile(type(self.prefill))),
            Path(inspect.getfile(type(self.decode))),
        }
        backend = (
            Path(torch.__file__).resolve().parent.parent
            / "sglang/srt/layers/attention/flashinfer_backend.py"
        )
        paths.add(backend)
        self.identity = dict(
            flashinfer=flashinfer.__version__,
            torch=torch.__version__,
            workspace_bytes=512 << 20,
            decode_use_tensor_cores=False,
            source_sha256={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
            },
        )

    def plan(self, prefill, position, rows):
        torch = self.torch
        self.rows = rows
        self.is_prefill = prefill
        self.indices = None
        self.indptr = torch.tensor(
            [0, rows if prefill else position + 1], dtype=torch.int32, device="cuda"
        )
        if prefill:
            self.prefill.plan(
                self.indptr,
                self.indptr,
                16,
                8,
                128,
                causal=True,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
                sm_scale=1 / math.sqrt(128),
            )
        else:
            self.indices = torch.arange(1, position + 2, dtype=torch.int32, device="cuda")
            self.last = torch.ones((1,), dtype=torch.int32, device="cuda")
            self.decode.plan(
                self.indptr,
                self.indices,
                self.last,
                16,
                8,
                128,
                1,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
                sm_scale=1 / math.sqrt(128),
            )

    def run(self, packed, cache):
        rows = self.rows
        q = packed[:rows, :2048].view(rows, 16, 128)
        if self.is_prefill:
            k = packed[:rows, 2048:3072].view(rows, 8, 128)
            v = packed[:rows, 3072:].view(rows, 8, 128)
            return self.prefill.forward(q, k, v, causal=True, sm_scale=1 / math.sqrt(128)).view(
                rows, 2048
            )
        pages = cache.shape[1]
        kv = (cache[0].view(pages, 1, 8, 128), cache[1].view(pages, 1, 8, 128))
        return self.decode.forward(q.contiguous(), kv, sm_scale=1 / math.sqrt(128)).view(rows, 2048)
