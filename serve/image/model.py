"""Build-side semantic tensor views, without copying or launching GPU work.

These are producer-owned storage/view declarations, never a free-memory map.
The Image compiler must bind them to its independently checked checkpoint and
mapping records before runtime use. No captured graph enters this manifest.
"""

import hashlib
import json
import math


def tensor_view(tensor):
    if tensor.device.type != "cuda":
        raise ValueError("Native model producer requires a CUDA tensor")
    shape, stride = list(tensor.shape), list(tensor.stride())
    if len(shape) != len(stride) or any(v <= 0 for v in shape) or any(v < 0 for v in stride):
        raise ValueError("Unsupported empty or negative-stride tensor view")
    element = tensor.element_size()
    pointer = tensor.data_ptr()
    storage = tensor.untyped_storage()
    base, capacity = storage.data_ptr(), storage.nbytes()
    span = (sum((n - 1) * s for n, s in zip(shape, stride)) + 1) * element
    if not base or pointer < base or span > capacity - (pointer - base):
        raise ValueError("Tensor view exceeds its producer storage")
    return dict(
        va=pointer,
        bytes=math.prod(shape) * element,
        span_bytes=span,
        shape=shape,
        stride=stride,
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        storage_va=base,
        storage_bytes=capacity,
        storage_offset_bytes=pointer - base,
    )


def describe(runner):
    """Declare actual model/rope/KV views from the existing SGLang runner.

    Retain duplicate names: tied weights are aliases of one backing, not two
    independent allocations. The consumer must preserve that relationship.
    This deliberately does not walk graph nodes, copy parameters, or guess
    tensor meaning from a GPU address or a captured kernel argument blob.
    """
    config = runner.model_config.hf_config.to_dict()
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    views = {}
    for role, tensors in [
        ("weight", runner.model.named_parameters(remove_duplicate=False)),
        ("constant", runner.model.named_buffers(remove_duplicate=False)),
    ]:
        for name, tensor in tensors:
            # Non-CUDA optional buffers are not part of this GPU Image. Model
            # weights must all be declared, rather than silently omitted.
            if role == "constant" and tensor.device.type != "cuda":
                continue
            if name in views:
                raise ValueError("Duplicate model tensor name: " + name)
            views[name] = dict(role=role, **tensor_view(tensor))
    if not any(v["role"] == "weight" for v in views.values()):
        raise ValueError("Model producer has no declared weights")
    pool = runner.token_to_kv_pool_allocator.get_kvcache()
    keys, values = pool.k_buffer, pool.v_buffer
    if not keys or len(keys) != len(values):
        raise ValueError("Unsupported or incomplete MHA KV pool")
    for layer, (key, value) in enumerate(zip(keys, values)):
        for field, tensor in [("k", key), ("v", value)]:
            name = f"kv.{layer}.{field}"
            if name in views:
                raise ValueError("Duplicate KV tensor name: " + name)
            views[name] = dict(role="kv", **tensor_view(tensor))
    return dict(
        format="modelos-native-model-v1",
        configuration=config,
        configuration_sha256=hashlib.sha256(encoded).hexdigest(),
        views=views,
        boundary="Producer tensor/storage declarations only; checkpoint bytes and GPU mapping "
        "ownership must be verified separately. No free pool or native Step qualification.",
    )
