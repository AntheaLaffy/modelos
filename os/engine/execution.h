/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_ENGINE_EXECUTION_H
#define MODELOS_ENGINE_EXECUTION_H
/* The Instance owns this state and every port operand through retirement.
 * The upload ticket belongs to this execution; a foreign/error result never
 * makes it reusable. Callbacks are serialized on the engine owner. */
enum {MOS_EXECUTION_PLACEMENT=6};
struct mos_execution {u32 phase;int error;u64 ticket;u32 retired;};
struct mos_execution_ports {
 void *owner;
 /*0 accepted with a nonzero owned ticket;1 synchronously fenced with
  * ticket0. Busy/error with a ticket retains ownership and is quarantined. */
 int (*upload_post)(void *,u64 *);
 int (*upload_poll)(void *,u64);
 int (*start)(void *),(*poll)(void *),(*observe)(void *),(*placement_poll)(void *);
 int (*retire)(void *),(*release)(void *);
};
int mos_execution_begin(struct mos_execution *);
int mos_execution_poll(struct mos_execution *,const struct mos_execution_ports *);
/*0 pending,1 retired,<0 error. Complete output remains borrowed while pending. */
int mos_execution_retire(struct mos_execution *,const struct mos_execution_ports *);
/*1 cancelled,0 release pending; only proven pre-publication errors qualify.
 * A provider must report uncertain acceptance as -117. */
int mos_execution_cancel(struct mos_execution *,const struct mos_execution_ports *);
#endif
