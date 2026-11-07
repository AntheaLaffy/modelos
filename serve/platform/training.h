/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_TRAINING_OBJECTS_H
#define MODELOS_TRAINING_OBJECTS_H
/* Caller-owned opaque Rust Job storage; role binding asserts size/alignment.
 * Exactly112 weight/moment1/moment2 triples. Serialize on the single owner. */
struct mos_training_job { u64 storage[680]; bool bound; };
struct mos_training_initial_parameter {u64 offset,bytes;};
int mos_role_training_bind(u64 *storage,size_t bytes,const struct mos_object_id *ids,size_t count);
int mos_role_training_release(u64 *storage);
/* Diagnostic immutable CPU receipt, held until VM exit like native fixtures.
 * NULL/0 queries whether the first forward has already been retained. */
int mos_native_training_receipt(const u8 *data,size_t bytes);
#endif
