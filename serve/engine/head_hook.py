"""Opt-in, single-GPU Qwen3 greedy-head experiment; full-logit fallback."""
import json
import os
from pathlib import Path

import torch

from certified_head import CertifiedHead


def install():
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.qwen3 import Qwen3ForCausalLM

    load = Qwen3ForCausalLM.load_weights
    get_logits = LogitsProcessor._get_logits
    sample = ModelRunner.sample
    context = {}

    def load_head(model, *args, **kwargs):
        result = load(model, *args, **kwargs)
        lp = model.logits_processor
        w = model.lm_head.weight
        assert w.dtype == torch.bfloat16 and tuple(w.shape) == (151936, 1024)
        assert not lp.do_tensor_parallel_all_gather and not lp.do_tensor_parallel_all_gather_dp_attn
        assert lp.logit_scale is None and not lp.final_logit_softcapping
        lp.engine_head = CertifiedHead(w, bits=8, selected_backend='gather', selection='tilemax')
        print('ENGINE_CERTIFIED_HEAD_READY', lp.engine_head.coarse_bytes, flush=True)
        return result

    def defer(lp, hidden, lm_head, metadata, embedding_bias=None, use_logits_buffer=True):
        if (hasattr(lp, 'engine_head') and hidden.dtype == torch.bfloat16
                and hidden.shape[0] in (1, 4, 16)
                and not metadata.extend_return_logprob and embedding_bias is None):
            context[len(hidden)] = (lp, lm_head, metadata)
            return hidden
        return get_logits(lp, hidden, lm_head, metadata, embedding_bias, use_logits_buffer)

    def eligible(runner, batch):
        s = batch.sampling_info
        observer = runner.sampling_observer
        penalizer = s.penalizer_orchestrator
        return (s.is_all_greedy and not batch.return_logprob
                and not any(s.grammars or []) and s.grammar_mask is None
                and s.acc_additive_penalties is None and s.acc_scaling_penalties is None
                and not (penalizer and penalizer.is_required)
                and not s.has_custom_logit_processor and s.logit_bias is None
                and s.sampling_mask_batch_indices is None
                and s.sampling_support_logprobs_capture_indices is None
                and not s.has_watermark_candidates
                and (observer is None or not observer.is_active(s)))

    def select(runner, output, batch):
        h = output.next_token_logits
        if h is None or h.dtype != torch.bfloat16 or h.shape[-1] != 1024:
            return sample(runner, output, batch)
        bucket = min(n for n in context if n >= len(h))
        lp, lm_head, metadata = context[bucket]
        real = len(h)
        padded = h if real == bucket else torch.cat([h, h.new_zeros((bucket-real, 1024))])
        head = lp.engine_head
        chosen = head.predict_fixed(padded) if eligible(runner, batch) else None
        if chosen is not None:
            output.auxiliary_device_output = None
            output.next_token_logprobs = None
            chosen = chosen[:real]
            runner.ngram_embedding_manager.update_after_decode(next_token_ids=chosen, forward_batch=batch)
        else:
            # Preserve the stock head shape and arithmetic for graph padding.
            # Non-greedy sampling, requested logits/logprobs and constraints
            # always take this complete-logit path.
            output.next_token_logits = get_logits(lp, padded, lm_head, metadata,
                                                  use_logits_buffer=False)[:real]
            chosen = sample(runner, output, batch)
        if head.stats['calls'] and head.stats['calls'] % 128 == 0:
            path = os.environ.get('ENGINE_HEAD_STATS')
            if path:
                Path(path).write_text(json.dumps(head.stats) + '\n')
        return chosen

    Qwen3ForCausalLM.load_weights = load_head
    LogitsProcessor._get_logits = defer
    ModelRunner.sample = select
