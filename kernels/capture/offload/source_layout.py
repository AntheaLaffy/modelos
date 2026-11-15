# SPDX-License-Identifier: MIT
"""Original Q8 state observation ABI; no state bytes, copies or device code."""
import struct

FIELDS = (
    "version", "mode", "rotated", "scale_group",
    "key", "value", "key_scale", "value_scale", "page_table",
    "logical_pages", "physical_slots", "max_cells",
    "kv_heads", "head_dim", "page_size", "index_width", "index_block",
    "tail", "dead", "pooled", "block_position", "pooled_rows",
    "host_key", "host_value", "host_key_scale", "host_value_scale",
    "slot_block", "slot_stamp", "slot_ref", "miss_block", "miss_slot", "control",
    "elastic_id",
)
WIRE = struct.Struct("<%dQ" % len(FIELDS))

def header():
    fields = "\n".join("    uint64_t " + name + ";" for name in FIELDS)
    return """/* SPDX-License-Identifier: MIT */
/* Generated from kernels/capture/offload/source_layout.py, the source observation ABI. */
#ifndef MODELOS_SOURCE_Q8_LAYOUT_H
#define MODELOS_SOURCE_Q8_LAYOUT_H
#include <stdint.h>
struct mos_source_q8_layout {
""" + fields + """
};
#ifdef __cplusplus
extern "C" {
#endif
void modelos_strata_q8_layout(const void *, const struct mos_source_q8_layout *)
    __attribute__((weak));
#ifdef __cplusplus
}
#endif
#endif
"""

def annotation():
    expressions = dict(
        version="1", mode="st.kv_mode", rotated="st.kv_rot",
        scale_group="strata::kernels::KV_Q8_GROUP",
        key="(uintptr_t)st.k_q", value="(uintptr_t)st.v_q",
        key_scale="(uintptr_t)st.k_scale", value_scale="(uintptr_t)st.v_scale",
        page_table="(uintptr_t)st.page_table", logical_pages="st.n_pages",
        physical_slots="st.n_slots", max_cells="st.max_cells",
        kv_heads="s.n_head_kv", head_dim="s.head_dim", page_size="s.page_size",
        index_width="s.idx_dim", index_block="s.idx_block",
        tail="(uintptr_t)st.idx_tail", dead="(uintptr_t)st.idx_dead",
        pooled="(uintptr_t)st.idx_pooled", block_position="(uintptr_t)st.idx_block_pos",
        pooled_rows="st.idx_pooled_rows", host_key="(uintptr_t)st.host.k_q",
        host_value="(uintptr_t)st.host.v_q", host_key_scale="(uintptr_t)st.host.k_scale",
        host_value_scale="(uintptr_t)st.host.v_scale",
        slot_block="(uintptr_t)st.map.slot_block", slot_stamp="(uintptr_t)st.map.slot_stamp",
        slot_ref="(uintptr_t)st.map.slot_ref", miss_block="(uintptr_t)st.map.miss_block",
        miss_slot="(uintptr_t)st.map.miss_slot", control="(uintptr_t)st.map.ctl",
        elastic_id="(uint64_t)(int64_t)st.kv_elastic",
    )
    values = ",\n".join("            (uint64_t)(" + expressions[name] + ")" for name in FIELDS)
    return """    // ModelOS: actual state geometry, including streamed/ring storage.
    if (modelos_strata_q8_layout && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid) {
        const mos_source_q8_layout observed = {
""" + values + """
        };
        modelos_strata_q8_layout(&st, &observed);
    }
"""

def recorder_source():
    return "\n" + header() + """
/* Source metadata only. Page table contents stay in the indexed checkpoint. */
void modelos_strata_q8_layout(const void *owner,const struct mos_source_q8_layout *state)
{
    if(!owner || !state || state->version!=1)_exit(229);
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(61,next_seq(),(uintptr_t)owner,sizeof(*state),0,0,0,state,sizeof(*state));
    pthread_mutex_unlock(&lock);inside=previous;
}
"""

def decode(data):
    if len(data) != WIRE.size:
        raise ValueError("Truncated source Q8 layout")
    row = dict(zip(FIELDS, WIRE.unpack(data)))
    if (row["version"] != 1 or row["mode"] > 2 or row["rotated"] > 1 or
        row["scale_group"] != 64 or row["head_dim"] == 0 or row["head_dim"] % row["scale_group"] or
        any(row[name] == 0 for name in (
            "key", "value", "key_scale", "value_scale", "page_table",
            "logical_pages", "physical_slots", "max_cells", "kv_heads", "page_size",
            "index_width", "index_block", "tail", "dead", "pooled", "block_position", "pooled_rows")) or
        row["physical_slots"] > row["logical_pages"] or
        row["logical_pages"] != (row["max_cells"] + row["page_size"] - 1) // row["page_size"]):
        raise ValueError("Invalid source Q8 layout")
    if row["mode"] == 0 and row["physical_slots"] != row["logical_pages"]:
        raise ValueError("Resident source Q8 pages differ from slots")
    if row["mode"] != 0 and any(row[name] == 0 for name in (
            "host_key", "host_value", "host_key_scale", "host_value_scale")):
        raise ValueError("Streamed source Q8 layout lacks authoritative host pools")
    if row["mode"] == 1 and any(row[name] == 0 for name in (
            "slot_block", "slot_stamp", "slot_ref", "miss_block", "miss_slot", "control")):
        raise ValueError("Streamed source Q8 layout lacks its residency map")
    if row["elastic_id"] >= 1 << 63:
        row["elastic_id"] -= 1 << 64
    return row
