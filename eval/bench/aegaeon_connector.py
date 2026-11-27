"""Explicit per-request turn checkpoints on the vLLM V1 KV interface.

Initial adapter scope is one full-attention KV group. This preserves the
computed boundary including a partial final block; it is not a best-effort
hash-prefix cache. No scene uses it before an actual function check.
"""
from dataclasses import dataclass, field
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata)
from eval.bench.aegaeon_kv import KVBlockStore, block_regions


@dataclass
class TurnMetadata(KVConnectorMetadata):
    loads: list = field(default_factory=list)


class AegaeonKVConnector(KVConnectorBase_V1):
    @property
    def requires_kv_delivery(self):
        return True

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        groups = kv_cache_config.kv_cache_groups
        if len(groups) != 1:
            raise NotImplementedError('Turn checkpoints currently support one attention KV group')
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        spec = groups[0].kv_cache_spec
        first = getattr(spec, 'first_spec', spec)
        if not isinstance(first, FullAttentionSpec):
            raise NotImplementedError('Turn checkpoints require full attention KV')
        self.block_size = spec.block_size
        self.catalog, self.pending_loads = {}, []
        self.finished_loads = set()
        self.store = None

    def register_kv_caches(self, kv_caches):
        import torch
        regions = block_regions(self._kv_cache_config, kv_caches)
        self.store = KVBlockStore(regions, self.block_size, torch.cuda.synchronize)

    def capture_active(self, entries, live_ids=None):
        if self.store is None:
            raise RuntimeError('Worker KV tensors are not registered')
        return self.store.capture(entries,retain=live_ids)

    def publish_checkpoints(self, entries, live_ids=None):
        retained = ({key:value for key,value in self.catalog.items() if key in live_ids}
                    if live_ids is not None else {})
        retained.update({request_id:tokens for request_id,tokens,blocks in entries})
        self.catalog = retained

    def discard_active(self, request_ids):
        if self.store is not None:
            self.store.discard(request_ids)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        saved = min(self.catalog.get(request.request_id, 0), request.num_tokens - 1)
        matched = max(0, saved - num_computed_tokens)
        return matched, matched > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            groups = blocks.get_block_ids()
            if len(groups) != 1:
                raise ValueError('Unexpected KV group count')
            self.pending_loads.append((request.request_id, tuple(groups[0])))

    def build_connector_meta(self, scheduler_output):
        metadata = TurnMetadata(self.pending_loads)
        self.pending_loads = []
        return metadata

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        for request_id, blocks in metadata.loads:
            self.store.restore(request_id, blocks)
            self.finished_loads.add(request_id)

    def wait_for_layer_load(self, layer_name):
        return None  # start_load_kv returns only after the whole load completes.

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return None  # Explicit paused capture_active is the checkpoint operation.

    def wait_for_save(self):
        return None  # capture_active completes its copies before returning.

    def get_finished(self, finished_req_ids):
        if self.store is not None:
            self.store.discard(finished_req_ids)
        ready, self.finished_loads = self.finished_loads, set()
        return None, ready or None

    def request_finished(self, request, block_ids):
        self.catalog.pop(request.request_id, None)
        return False, None


def capture_worker(worker, entries, live_ids=None):
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    return get_kv_transfer_group().capture_active(entries,live_ids)


def discard_worker(worker, request_ids):
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    get_kv_transfer_group().discard_active(request_ids)
