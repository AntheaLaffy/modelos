# SPDX-License-Identifier: MIT
"""Render typed program/input layouts, without installing a Linux service."""

import importlib.util
import json
from serve.image.native_model import producer_commit
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

ROLES = {
    "IDS": ["input_ids"],
    "POSITIONS": ["positions"],
    "CACHES": ["out_cache_loc"],
    "LENGTHS": ["seq_lens"],
    "REQUESTS": ["req_pool_indices"],
    "EXTEND_LENGTHS": ["extend_seq_lens"],
    "EXTEND_OFFSETS": ["extend_start_loc"],
    "PREFIX_LENGTHS": ["extend_prefix_lens"],
    "INDPTR": ["kv_indptr"],
    "INDICES": ["cuda_graph_kv_indices", "kv_indices"],
    "SPLITS": ["cuda_graph_num_kv_splits", "num_kv_splits"],
    "UNEVEN": ["cuda_graph_uneven_batch", "uneven_batch"],
    "QO": ["qo_indptr"],
}


def slot_find(slots, suffixes, prefixes, required=False):
    for suffix in suffixes:
        for prefix in prefixes:
            found = [
                v
                for name, v in slots.items()
                if name.startswith(prefix)
                and name.endswith("." + suffix)
                and v.get("bytes", 0)
            ]
            if not found:
                continue
            assert len({x["va"] for x in found}) == 1, (prefix, suffix, found)
            return max(found, key=lambda v: v["bytes"])
    assert not required, (prefixes, suffixes)
    return None


def generate(root, target, state=None):
    root = Path(root)
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "family.json").read_text())
    batch = manifest["batch_size"]
    slots = max(16, batch + 1)
    if state is None:
        image = json.loads((root / "capture/image.json").read_text())
        state = image["checkpoints"][0]
    identities = {
        b["memory"]: b["allocation"] for b in manifest["bindings"] if b["memory"]
    }

    def bind(value):
        if value is None:
            return "{0}"
        m = next(
            m
            for m in state["gpu_mappings"]
            if m["va"] <= value["va"]
            and value["va"] + value["bytes"] <= m["va"] + m["bytes"]
        )
        width = {
            "torch.int64": 8,
            "torch.uint64": 8,
            "torch.int32": 4,
            "torch.bool": 1,
        }[value["dtype"]]
        return "{%d,%d,%dULL,%d}" % (
            identities[m["memory"]],
            width,
            m["offset"] + value["va"] - m["va"],
            value["bytes"] // width,
        )

    quantum = max(
        p["tokens"] // p["batch"]
        for p in manifest["programs"]
        if p["kind"] == "prefill"
    )
    maximum = manifest.get("max_request_prompt", quantum)
    sequence = maximum + 128
    config = manifest["programs"][0].get(
        "attention_config",
        dict(max_splits=8, static_splits=False, cores=170, heads=16, kv_heads=8),
    )
    assert all(
        p.get("attention_config", config) == config for p in manifest["programs"]
    )
    all_slots = manifest["programs"][0]["slots"]
    table = slot_find(
        all_slots,
        ["req_to_token"],
        ["runner.req_to_token_pool", "batch.req_to_token_pool"],
        True,
    )
    assert (
        table["dtype"] == "torch.int32"
        and table["shape"][0] > slots
        and table["stride"][1] == 1
    )
    # The vocabulary is the logits width the captured program actually writes.
    logits = slot_find(
        all_slots,
        ["next_token_logits_buffer"],
        ["runner.decode_cuda_graph_runner.buffers."],
        True,
    )
    vocab = logits["shape"][-1]
    free = slot_find(
        all_slots, ["free_pages"], ["runner.token_to_kv_pool_allocator."], True
    )
    assert free["shape"][0] > slots * sequence, "Need disjoint Request KV capacity"
    pointers = slot_find(
        all_slots, ["k_data_ptrs"], ["runner.token_to_kv_pool_allocator."], True
    )
    for p in manifest["programs"]:
        assert (
            slot_find(
                p["slots"],
                ["k_data_ptrs"],
                ["runner.token_to_kv_pool_allocator."],
                True,
            )["va"]
            == pointers["va"]
        ), "Programs do not share KV storage"
    lines = [
        "/* Generated typed input layout, never GPU program bytes. */",
        "#define GENERIC_BATCH %d\n#define GENERIC_SLOTS %d\n#define GENERIC_MAX_PROMPT %d\n#define GENERIC_SEQUENCE %d\n#define GENERIC_MAX_TOKENS %d\n#define GENERIC_TABLE_STRIDE %d\n#define GENERIC_MAX_SPLITS %d\n#define GENERIC_STATIC_SPLITS %d\n#define GENERIC_VOCAB %d"
        % (
            batch,
            slots,
            maximum,
            sequence,
            max(p["tokens"] for p in manifest["programs"]),
            table["stride"][0],
            config["max_splits"],
            config["static_splits"],
            vocab,
        ),
        "enum {" + ",".join("GENERIC_" + r for r in ROLES) + ",GENERIC_ROLES};",
        "#define GENERIC_DEFAULT_QUANTUM %d" % quantum,
        "struct generic_slot {unsigned allocation,width;NvU64 offset;unsigned elements;};",
        "struct generic_reset {NvU64 va;unsigned char before[8];};",
        "struct generic_program {unsigned phase,batch,tokens,first,count,reset_first,resets,patch_first,patches,resident,grouped,prefix,sampler_first;struct generic_slot output,device_output,inputs[GENERIC_ROLES];};",
        "struct generic_patch {unsigned submission,write,offset,bytes;};",
        "static const struct generic_slot generic_table=" + bind(table) + ";",
    ]
    values = slot_find(
        all_slots, ["v_data_ptrs"], ["runner.token_to_kv_pool_allocator."], True
    )
    lines += [
        "#define GENERIC_SHARED_KV_SLOTS %d" % (64 * sequence + 1),
        "static const struct generic_slot generic_k_data=" + bind(pointers) + ";",
        "static const struct generic_slot generic_v_data=" + bind(values) + ";",
    ]
    resets = []
    programs = []
    patches = []
    launches = json.loads((root / "capture/streams.json").read_text())["launches"]
    for p in manifest["programs"]:
        prefix = p.get("prefix_lengths") or [0] * p["batch"]
        assert len(set(prefix)) == 1, (
            "A mixed-prefix frame needs a typed per-row program contract"
        )
        inputs = []
        for role, suffixes in ROLES.items():
            prefixes = (
                ["batch."]
                if p["kind"] == "prefill"
                and role
                in [
                    "IDS",
                    "POSITIONS",
                    "CACHES",
                    "LENGTHS",
                    "REQUESTS",
                    "EXTEND_LENGTHS",
                    "EXTEND_OFFSETS",
                    "PREFIX_LENGTHS",
                ]
                else ["buffers."]
                if role in ["IDS", "POSITIONS", "CACHES", "LENGTHS", "REQUESTS"]
                else ["attention.", "runner.attn_backend."]
            )
            if p["kind"] == "prefill" and role in ["INDPTR", "INDICES", "QO"]:
                prefixes = [
                    "runner.attn_backend.forward_metadata.",
                    "runner.attn_backend.",
                ]
                if role == "INDICES":
                    suffixes = ["kv_indices"]
            value = slot_find(
                p["slots"],
                suffixes,
                prefixes,
                role in ["IDS", "POSITIONS", "CACHES", "LENGTHS", "REQUESTS"]
                or (p["kind"] == "decode" and role in ["INDPTR", "INDICES", "SPLITS"])
                or (
                    any(prefix)
                    and role
                    in [
                        "INDPTR",
                        "INDICES",
                        "PREFIX_LENGTHS",
                        "EXTEND_LENGTHS",
                        "EXTEND_OFFSETS",
                        "QO",
                    ]
                ),
            )
            inputs.append(bind(value))
        first = len(resets)
        resets += p["resets"]
        patch_first = len(patches)
        patches += p.get("resident_updates", [])
        commands = launches[p["first"] : p["first"] + p["count"]]
        sampler_first = next(
            (i for i, s in enumerate(commands) if s["phase"].endswith("-after")),
            len(commands),
        )
        assert all(
            s["phase"].endswith("-before") for s in commands[:sampler_first]
        ) and all(s["phase"].endswith("-after") for s in commands[sampler_first:]), (
            "Noncontiguous model/sampler capture boundary"
        )
        programs.append(
            "{%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,{%s}}"
            % (
                p["kind"] == "decode",
                p["batch"],
                p["tokens"],
                p["first"],
                p["count"],
                first,
                len(p["resets"]),
                patch_first,
                len(patches) - patch_first,
                bool(p.get("joined_graph")),
                bool(p.get("grouped")),
                prefix[0],
                sampler_first,
                bind(p["output"]),
                bind(p.get("device_output", p["output"])),
                ",".join(inputs),
            )
        )
    lines += [
        "static const struct generic_reset generic_resets[]={"
        + ",".join(
            "{%dULL,{%s}}" % (r["va"], ",".join(map(str, bytes.fromhex(r["before"]))))
            for r in resets
        )
        + "};",
        "static const struct generic_patch generic_patches[]={"
        + ",".join(
            "{%d,%d,%d,%d}" % (p["submission"], p["write"], p["offset"], p["bytes"])
            for p in patches
        )
        + "};",
        "static const struct generic_program generic_programs[]={"
        + ",".join(programs)
        + "};",
    ]
    spec = importlib.util.spec_from_file_location(
        "modelos_split_plan", REPO / "serve/gpu-l1/production/split_plan.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    uniform = module.uniform
    lines += [
        "static const unsigned char generic_uniform[GENERIC_SLOTS+1][GENERIC_SEQUENCE+1]={"
        + ",".join(
            "{"
            + ",".join(
                str(
                    max(
                        1,
                        uniform(
                            n,
                            b,
                            config["cores"],
                            config["max_splits"],
                            config["heads"],
                            config["kv_heads"],
                        ),
                    )
                )
                for n in range(sequence + 1)
            )
            + "}"
            for b in range(1, slots + 1)
        )
        + "};"
    ]
    # Index zero is unused; preserve direct indexing by physical graph bucket.
    lines[-1] = lines[-1].replace("={", "={{0},", 1)
    (target / "family-data.h").write_text("\n".join(lines) + "\n")

    weights = list(bytes.fromhex(producer_commit()).ljust(32, b"\0"))
    code = weights
    (target / "image.rs").write_text(
        f"const IMAGE_ID:Identity=Identity{{weights:{weights},code:{code},layout:3,platform:120,adapter:2}};\n"
        + f"const IMAGE_BOUNDS:Envelope=Envelope{{host:24<<30,device:30<<30,weights_host:12<<30,weights_device:12<<30,request_host:1<<20,request_device:1<<27,max_prompt:{maximum},max_output:128,max_sequence:{sequence},vocab:{vocab},max_batch:{batch},prefill_quantum:{quantum}}};\n"
    )
    return dict(
        batch=batch,
        slots=slots,
        maximum=maximum,
        sequence=sequence,
        quantum=quantum,
        vocab=vocab,
    )
