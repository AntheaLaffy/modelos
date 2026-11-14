#include "platform.h"
void get_random_bytes(void *, size_t);
/* SPDX-License-Identifier: MIT */
/* M1: one owner, fixed connection storage and direct text/Step calls. The
 * existing smoltcp/virtio boundary owns TCP buffers and retransmission. */
#include "bridge.h"
#include "core.h"
#include "../dev/disk/cache.h"
#include "net.h"
#include "../../os/platform/objects.h"
#include "../../os/platform/profile.h"
#include "../engine/policy/policy.h"
#include "instance-path.h"
#include "instance-control.h"
#include "activation-control.h"
#include "../engine/policy/idle-policy.h"
#define OWNER_REQUESTS 128
#define OWNER_BATCH MOS_REQUEST_CAPACITY
#define HEAD_BYTES (16U << 10)
#define BODY_BYTES (128U << 10)
#define EVENT_BYTES (64U << 10)
/* Encoded token storage follows the admitted HTTP body capacity. Model
 * context limits belong to its Image; no per-request prompt limit lives here. */
#define WIRE_WORDS (4 + OWNER_BATCH * 3 + BODY_BYTES)
#define RAW_EVENTS 129
struct raw_event {
    u32 op, value;
};
struct owner_request {
    bool active, retire_ready;
    unsigned connection;
    u64 session, instance;
    unsigned text_id;
    struct mos_text_model *text;
    struct mos_handle handle;
    unsigned head, tail;
    struct raw_event events[RAW_EVENTS];
};
static struct owner_request requests[OWNER_REQUESTS];
/* Owner-thread policy input: two Instances currently retain HTTP Requests.
 * No model name, readiness-only resident, or captured address is inferred. */
int mos_owner_peer_requests(void) {
    u64 first=0;
    for(unsigned i=0;i<OWNER_REQUESTS;i++)if(requests[i].active) {
        if(first && first!=requests[i].instance)return 1;
        first=requests[i].instance;
    }
    return 0;
}
enum connection_phase { HEAD, BODY, PARSE, TOKENIZE, ADOPT, ADMIT, STREAM, RESPONSE, LOST };
struct owner_connection {
    bool used, admitted, served; /* served: finished a Request, kept alive */
    enum connection_phase phase;
    int wire_bytes;
    /* arrival orders adoption and admission; held/adopt_held mark a Model
     * without room this pass */
    u64 session, deadline, instance, arrival, held, adopt_held;
    struct mos_text_model *text;
    unsigned have, length, body_have, count, live, ended, tx_have, tx_sent, tx_terminal,
        pipeline_have;
    bool tx_final, read_eof, wake_requested;
    unsigned ids[OWNER_BATCH], slots[OWNER_BATCH];
    struct mos_handle handles[OWNER_BATCH];
    char header[HEAD_BYTES + 1], body[BODY_BYTES];
    u32 wire[WIRE_WORDS];
    char tx[EVENT_BYTES + 64];
};
static void clear_client(struct owner_connection *c) {
    memset(c, 0, offsetof(struct owner_connection, header));
}
/* Sized at serve start from the default Image's batch; see modelos_serve_worker. */
static struct owner_connection *clients;
static unsigned connections;
static u64 arrivals, admission_passes, adoption_passes;
static struct mos_event completed[OWNER_BATCH];
static struct mos_submission submissions[OWNER_BATCH];
static unsigned receive_cursor, event_cursor, write_cursor;
static u64 step_cursor;
static u64 flash_instance;
static struct engine_instance *flash_loading;
static bool flash_failed, flash_unload, flash_park_requested, flash_placing;
static u64 next_session;
static u64 cancellations;
static u64 admitted_total, done_total, tokens_in, tokens_out, refused_total;
static u64 step_started, step_histogram[8];
static bool drain_requested, unload_requested, model_loading, control_failed;
static bool park_requested, model_placing;
/* A failed activation keeps its context reachable until guest recovery. */
static struct engine_instance *copy_failed_context;
static bool copy_control_failed;
extern int role_model_image_release(void), role_model_image_post(void), role_model_image_poll(void);
extern int mos_owner_text_core(void);
static u64 max_busy_poll_ns, max_encode_ns, max_busy_encode_ns, max_event_ns,
    max_busy_event_ns, max_net_poll_ns, max_post_ns;
static unsigned max_busy_encode_bytes;
static bool component_timers;
static u64 max_poll_gap_ns, max_finish_to_post_ns, last_poll_ns, finished_ns;
static u64 max_completion_to_post_bound_ns, last_pending_ns;
static int text_connection = -1;
static u64 text_started;
/* Profiled: the first admitted request's text start and its first token event. */
static u64 profile_request_ns, profile_first_token_ns;
/* Profiled: owner connections by phase when TCP last deferred a SYN; the
 * first entry counts served keep-alives waiting empty in HEAD. */
static u64 full_seen;
static u32 full_http[LOST + 2];
static bool text_started_busy;
static u64 encode_overlap_events, encode_overlap_releases, idle_released;
extern int mos_engine_profile(u32, u64 *);
enum profile_stage {
    CORE_POLL,
    CORE_POST,
    TEXT_POLL,
    NET_POLL,
    SEND,
    EVENT,
    RECEIVE,
    FLUSH,
    ACTIVE_LOOP,
    IDLE_WAIT,
    PROFILE_STAGES
};
static u64 profile_ns[PROFILE_STAGES], profile_loops, profile_tokens;
static u64 profile_output_batches, profile_events, profile_flushes;
static u64 profile_since(enum profile_stage stage, u64 begin) {
    if (!begin)
        return 0;
    u64 end = ktime_get_ns();
    profile_ns[stage] += end - begin;
    return end;
}
/* Every active Instance contributes through the same producer wire layout.
 * This includes offload Models rather than sampling only the default model. */
static int engine_profiles(u32 op,u64 *out) {
 struct mos_instance_info info;u64 after=0;
 if(out)mos_profile_reset(out,0);
 int rc;
 while((rc=mos_instance_next(after,&info))>0) {
  u64 values[MOS_PROFILE_WORDS]={};after=info.id;
  /* Registry state0 is Retired: its engine context has been freed, and
   * no active producer or Request contributes a profile. */
  if(info.state==0)continue;
  rc=mos_instance_profile(info.id,op,out?values:NULL);if(rc)return rc;
  if(out)mos_profile_merge(out,values);
 }
 return rc;
}
static int reset_timers(u32 op) {
    /* The caller drains Requests first. Do not reset counters under a text Op
     * or turn a live device interval into a falsely complete timing sample. */
    if (mos_in_flight() || mos_owner_text_profile(1, NULL))
        return -EBUSY;
    if (engine_profiles(op, NULL))
        return -EIO;
    max_busy_poll_ns = max_encode_ns = max_busy_encode_ns = max_event_ns = max_busy_event_ns =
        max_net_poll_ns = max_post_ns = max_poll_gap_ns = max_finish_to_post_ns =
            max_completion_to_post_bound_ns = 0;
    max_busy_encode_bytes = 0;
    last_poll_ns = finished_ns = last_pending_ns = 0;
    memset(profile_ns, 0, sizeof(profile_ns));
    profile_loops = profile_tokens = 0;
    profile_output_batches = profile_events = profile_flushes = 0;
    profile_request_ns = profile_first_token_ns = 0;
    mos_net_diagnostics(NULL, 0, 1);
    full_seen = 0;
    memset(full_http, 0, sizeof(full_http));
    encode_overlap_events = encode_overlap_releases = 0;
    component_timers = true;
    return 0;
}

/* Newer NICs batch ring publication; old M2 NICs publish inside send.
 * Keep the stable stream API while accepting either hardware boundary. */
extern void mos_nic_flush(void) __weak;
void mos_panic(void) { panic("owner core invariant"); }
static bool any_flight(void) {
    struct mos_instance_info info; u64 after=0;
    while (mos_instance_next(after,&info)>0) {
        after=info.id;
        if (mos_in_flight_for(info.id)>0) return true;
    }
    return false;
}
/* Copy-only lifecycle completion has no guaranteed interrupt. Keep polling
 * the existing placement owner until its exact fence changes this state. */
static bool any_placement(void) {
    struct mos_instance_info info;u64 after=0;
    while(mos_instance_next(after,&info)>0) {
        after=info.id;
        if(info.state==6||info.state==7)return true;
    }
    return false;
}
static bool default_drained(void) {
    struct mos_accounting a;
    mos_stats(&a);
    return !a.live && text_connection<0;
}
static unsigned request_slot(u64 instance,u64 session,unsigned text_id) {
    for (unsigned i=0;i<OWNER_REQUESTS;i++)
        if (requests[i].active && requests[i].instance==instance &&
            requests[i].session==session && requests[i].text_id==text_id) return i+1;
    return 0;
}
/* Registry iteration cursors name live entries. Invalidate the owner's
 * persistent rotation cursor only after that entry was actually destroyed. */
static int owner_instance_destroy(u64 instance) {
    int rc=mos_instance_destroy(instance);
    if(!rc && step_cursor==instance)step_cursor=0;
    return rc;
}
static bool native_copy_info(u64 id,struct mos_instance_info *out) {
 struct mos_instance_info info;u64 after=0;
 while(mos_instance_next(after,&info)>0) {
  after=info.id;
  if(info.id==id&&id!=mos_instance_default()&&mos_instance_is_native(info.id)) {
   *out=info;return true;
  }
 }
 return false;
}
static void poll_native_copies(void) {
 if(copy_control_failed)return;
 struct mos_instance_info info;u64 after=0;
 while(mos_instance_next(after,&info)>0) {
  after=info.id;
  if(info.id==mos_instance_default()||!mos_instance_is_native(info.id)||mos_copy_activation_owns(info.id))continue;
  int rc=mos_copy_park_progress(&info,text_connection<0);
  if(rc){copy_control_failed=true;pr_err("MODEL_COPY_CONTROL_FAIL instance=%llu status=%d\n",info.id,rc);return;}
 }
}
static u64 flash_state(void) {
    struct mos_instance_info info;u64 after=0;
    while (mos_instance_next(after,&info)>0) {
        after=info.id;if(info.id==flash_instance)return info.state;
    }
    return 0;
}
static const char *flash_state_name(void) {
    static const char *const names[]={"unloaded","ready","quiescing","drained",
        "failed","retained","restoring","parking"};
    if(flash_failed)return "failed";
    if(flash_loading)return "loading";
    if(flash_unload)return "quiescing";
    if(flash_park_requested)return "quiescing";
    u64 state=flash_state();return state<ARRAY_SIZE(names)?names[state]:"failed";
}
static void poll_flash_control(void) {
    if (flash_loading && !flash_failed) {
        static u64 last_poll,last_ns;
        u64 now=role_now_ns();
        if(now-last_ns>=2000000000ULL) {
            u32 phase=mos_engine_image_phase(flash_loading);
            pr_info("ROLE_FLASH_HTTP_LOAD_STALL phase=%u polls=%llu\n",phase,
                (unsigned long long)(++last_poll));
            last_ns=now;
        }
        int rc=mos_engine_image_poll(flash_loading);
        if (rc>0) {
            rc=mos_instance_adopt(mos_engine_instance_image(flash_loading),flash_loading,0,&flash_instance);
            if (!rc) {
                flash_loading=NULL;drain_requested=false;
                pr_info("ROLE_FLASH_HTTP_READY instance=%llu model=Qwen3.8-Flash-Next\n",flash_instance);
            }
        }
        if (rc<0) {
            /* Retain a partial activation with every accepted/uncertain Op. */
            flash_failed=true;
            pr_info("ROLE_FLASH_HTTP_LOAD_ERROR status=%d phase=%u retained=1\n",rc,
                mos_engine_image_phase(flash_loading));
        }
    }
    if (flash_park_requested && flash_instance && !flash_failed) {
        struct mos_accounting a;
        if (!mos_stats_for(flash_instance,&a) && !a.live && text_connection<0) {
            int rc=mos_park_for(flash_instance);
            flash_park_requested=false;
            if(rc)flash_failed=true;else flash_placing=true;
        }
    }
    if (flash_placing && !flash_failed) {
        int rc=mos_placement_poll_for(flash_instance);
        if(!rc)return;
        flash_placing=false;if(rc<0){flash_failed=true;return;}
    }
    if (flash_unload && flash_instance && !flash_placing) {
        struct mos_accounting a;
        if (mos_stats_for(flash_instance,&a)||a.live||text_connection>=0) return;
        /* Complete the drained placement Step before retiring metadata. */
        if (flash_state()==3) {
            int rc=mos_park_for(flash_instance);
            if(rc) {
                pr_err("MODEL_RETIRE_ERROR instance=%llu stage=placement status=%d\n",flash_instance,rc);
                flash_failed=true;
            } else flash_placing=true;
            return;
        }
        int rc=mos_stop_for(flash_instance);
        if (!rc) rc=owner_instance_destroy(flash_instance);
        if (!rc) {
            flash_instance=0;flash_unload=false;
        }
        else if (rc!=-EBUSY) {pr_err("MODEL_RETIRE_ERROR instance=%llu stage=metadata status=%d\n",flash_instance,rc);flash_failed=true;}
    }
}
static void release_request(unsigned id) {
    struct owner_request *r = &requests[id - 1];
    struct owner_connection *c = &clients[r->connection];
    if (mos_ack_for(r->instance,r->session, r->handle, ktime_get_ns()))
        panic("owner release fence id=%u", id);
    mos_owner_text_drop_for(r->text,r->text_id);
    if (text_connection >= 0)
        encode_overlap_releases++;
    r->active = false;
    done_total++;
    if (!c->live)
        panic("owner live underflow");
    c->live--;
    c->ended++;
}
static void lose_connection(unsigned index) {
    struct owner_connection *c = &clients[index];
    if (c->phase == LOST)
        return;
    mos_net_abort(index);
    c->phase = LOST;
    c->tx_have = c->tx_sent = 0;
    for (unsigned j = 0; j < c->count; j++) {
        unsigned id = c->slots[j];
        if (!c->admitted) {
            mos_owner_text_drop_for(c->text,c->ids[j]);
            continue;
        }
        if (!id || id > OWNER_REQUESTS)
            continue;
        struct owner_request *r = &requests[id - 1];
        if (r->active && r->connection == index && r->session == c->session) {
            if (r->retire_ready)
                release_request(id);
            else if (mos_cancel_for(r->instance,r->session, r->handle))
                panic("owner cancel id=%u", id);
        }
    }
    if (!c->live)
        clear_client(c);
}
static void response(unsigned index, const char *json) {
    struct owner_connection *c = &clients[index];
    size_t bytes = strlen(json);
    c->tx_have =
        scnprintf(c->tx, sizeof(c->tx),
                  "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                  "%zu\r\nConnection: keep-alive\r\n\r\n%s",
                  bytes, json);
    c->tx_sent = 0;
    c->phase = RESPONSE;
    c->tx_final = true;
}
/* Empty-body controls share HTTP keep-alive with generation. The client may
 * close first; repeated short commands must not fill server TIME_WAIT slots. */
static void control_response(unsigned index, unsigned status, const char *json) {
    struct owner_connection *c = &clients[index];
    const char *reason = status == 200 ? "OK" : status == 202 ? "Accepted" :
        status == 409 ? "Conflict" : status == 400 ? "Bad Request" :
        status == 404 ? "Not Found" : "Service Unavailable";
    c->tx_have = scnprintf(c->tx, sizeof(c->tx),
        "HTTP/1.1 %u %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: %s\r\n\r\n%s", status, reason, strlen(json),
        c->read_eof ? "close" : "keep-alive", json);
    c->tx_sent = 0; c->phase = RESPONSE;
    c->tx_final = true; c->pipeline_have = 0;
}
static void refuse(unsigned index) {
    struct owner_connection *c = &clients[index];
    if (!c->admitted)
        for (unsigned j = 0; j < c->count; j++) mos_owner_text_drop_for(c->text,c->ids[j]);
    c->count = 0;
    refused_total++;
    c->read_eof = true;
    control_response(index, 503, "{\"error\":\"model admission closed\"}");
}
extern const char *mos_engine_native_model_name(void);
static const char *default_model_name(void) {
    return role_has_gpu ? mos_engine_native_model_name() : "checked-CPU-fixture";
}
static const char *control_state(u64 state) {
    static const char *const names[] = {"unloaded", "ready", "quiescing", "drained",
                                        "failed", "retained", "restoring", "parking"};
    return control_failed ? "failed" : model_loading ? "loading" :
        state < ARRAY_SIZE(names) ? names[state] : "failed";
}
/* Preserve named default/Flash controls while exposing private copies. The
 * complete registry state/accounting lives separately in instance_profiles. */
static int control_models_snapshot(char *json,size_t capacity) {
    u64 management[3]={0};mos_management(management);
    struct mos_accounting flash={0};if(flash_instance)mos_stats_for(flash_instance,&flash);
    int n=scnprintf(json,capacity,
        "{\"id\":\"%s\",\"state\":\"%s\",\"default_instance\":%llu},"
        "{\"id\":\"Qwen3.8-Flash-Next\",\"state\":\"%s\",\"instance\":%llu,\"live\":%llu,\"steps\":%llu}",
        default_model_name(),control_state(management[0]),(unsigned long long)mos_instance_default(),
        flash_state_name(),(unsigned long long)flash_instance,(unsigned long long)flash.live,(unsigned long long)flash.steps);
    static const char *const names[]={"unloaded","ready","quiescing","drained",
        "failed","retained","restoring","parking"};
    struct mos_instance_info info;u64 after=0;
    while(mos_instance_next(after,&info)>0) {
        after=info.id;
        if(info.id==mos_instance_default() || info.id==flash_instance)continue;
        n+=scnprintf(json+n,capacity-n,
            ",{\"id\":\"native-copy-%llu\",\"state\":\"%s\",\"instance\":%llu,\"image\":%llu,\"live\":%llu}",
            (unsigned long long)info.id,info.state<ARRAY_SIZE(names)?names[info.state]:"failed",
            (unsigned long long)info.id,(unsigned long long)info.image,(unsigned long long)info.live);
    }
    return n;
}
/* Counts connections, not requests within an unparsed batch. Unrouted input
 * is visible separately and conservatively blocks every Model's retirement. */
static void http_waiting_for(u64 instance,u64 out[3]) {
    memset(out,0,3*sizeof(*out));
    for(unsigned i=0;i<connections;i++) {
        const struct owner_connection *c=&clients[i];
        if(!c->used)continue;
        if(c->phase==HEAD) {if(c->have)out[2]++;continue;}
        if(c->phase<BODY || c->phase>STREAM)continue;
        if(!c->instance){out[2]++;continue;}
        if(c->instance!=instance)continue;
        out[1]++;
        if(c->phase<=ADMIT)out[0]++;
    }
}
/* These bytes are budget accounting, not a physical residency measurement.
 * Failed/quarantined Instances remain visible with unavailable fields null. */
static int control_instance_snapshot(char *json,size_t capacity,u64 instance) {
    u64 management[3]={0};struct mos_accounting accounting={0};
    int mr=mos_management_for(instance,management),ar=mos_stats_for(instance,&accounting);
    int n=scnprintf(json,capacity,",\"management_status\":%d,\"accounting_status\":%d",mr,ar);
    if(mr)n+=scnprintf(json+n,capacity-n,",\"queued\":null,\"running\":null");
    else n+=scnprintf(json+n,capacity-n,",\"queued\":%llu,\"running\":%llu",
        (unsigned long long)management[1],(unsigned long long)management[2]);
    if(ar)n+=scnprintf(json+n,capacity-n,",\"accounted_host_bytes\":null,\"accounted_device_bytes\":null,\"admitted\":null,\"released\":null,\"steps\":null");
    else n+=scnprintf(json+n,capacity-n,",\"accounted_host_bytes\":%llu,\"accounted_device_bytes\":%llu,\"admitted\":%llu,\"released\":%llu,\"steps\":%llu",
        (unsigned long long)accounting.host,(unsigned long long)accounting.device,
        (unsigned long long)accounting.admitted,(unsigned long long)accounting.released,
        (unsigned long long)accounting.steps);
    struct mos_prefix_stats prefix;u64 prefix_sources[3];
    int pr=mos_prefix_stats_for(instance,&prefix,prefix_sources);
    n+=scnprintf(json+n,capacity-n,",\"prefix_status\":%d",pr);
    if(pr)n+=scnprintf(json+n,capacity-n,",\"prefix_hits\":null,\"prefix_publishes\":null,\"prefix_skipped_tokens\":null");
    else n+=scnprintf(json+n,capacity-n,",\"prefix_hits\":%llu,\"prefix_publishes\":%llu,\"prefix_skipped_tokens\":%llu,"
        "\"prefix_vram_tokens\":%llu,\"prefix_ram_tokens\":%llu,\"prefix_disk_tokens\":%llu",
        prefix.hits,prefix.publishes,prefix.skipped_tokens,prefix_sources[0],prefix_sources[1],prefix_sources[2]);
    u64 http[3];http_waiting_for(instance,http);
    struct mos_idle_policy *idle=mos_idle_find(instance);
    n+=scnprintf(json+n,capacity-n,
        ",\"http_waiting_connections\":%llu,\"http_active_connections\":%llu,\"http_unrouted_connections\":%llu,"
        "\"idle_after_ns\":%llu,\"idle_since_ns\":%llu,\"idle_deadline_ns\":%llu,\"idle_park_posts\":%llu,\"idle_status\":%d,"
        "\"http_wake_posts\":%llu,\"http_wake_started_ns\":%llu,\"http_wake_ready_ns\":%llu",
        (unsigned long long)http[0],(unsigned long long)http[1],(unsigned long long)http[2],
        (unsigned long long)(idle?idle->after_ns:0),(unsigned long long)(idle?idle->idle_since:0),
        (unsigned long long)(idle?idle->deadline:0),(unsigned long long)(idle?idle->parks:0),idle?idle->status:0,
        (unsigned long long)(idle?idle->wake_posts:0),(unsigned long long)(idle?idle->wake_started:0),
        (unsigned long long)(idle?idle->wake_ready:0));
    u64 storage[MOS_STORAGE_WORDS];int sr=mos_instance_storage(instance,storage);
    n+=scnprintf(json+n,capacity-n,",\"storage_status\":%d,\"storage\":",sr);
    if(sr)n+=scnprintf(json+n,capacity-n,"null");
    else {
        static const char *const fields[]={"owner","weights_ram_bytes","weights_vram_bytes",
            "working_tensor_ram_bytes","working_tensor_vram_bytes","kv_ram_bytes","kv_vram_bytes","frames_ram_bytes","frames_vram_bytes","kv_idle_vram_bytes","kv_reserved_va_bytes"};
        n+=scnprintf(json+n,capacity-n,"{");
        for(unsigned i=0;i<MOS_STORAGE_WORDS;i++)n+=scnprintf(json+n,capacity-n,"%s\"%s\":%llu",i?",":"",fields[i],(unsigned long long)storage[i]);
        n+=scnprintf(json+n,capacity-n,"}");
    }
    return n;
}
static void control_stats(unsigned index, unsigned status) {
    struct mos_accounting a, flash={0}; u64 m[3], bytes[15];
    if (flash_instance) mos_stats_for(flash_instance,&flash);
    mos_stats(&a); mos_management(m);
    u64 objects = mos_role_object_stats(bytes);
    /* The control connection has no text Op borrowing its body. */
    char *json = clients[index].body;
    int n = scnprintf(json, BODY_BYTES,
        "{\"instance_snapshot_version\":1,\"admitted\":%llu,\"queued\":%llu,\"running\":%llu,\"done\":%llu,"
        "\"live\":%llu,\"refused\":%llu,\"cancelled\":%llu,\"tokens_in\":%llu,"
        "\"tokens_out\":%llu,\"admission_open\":%s,\"drained\":%s,\"models\":[",
        admitted_total, m[1], m[2], done_total, a.live, refused_total,
        cancellations, tokens_in, tokens_out, drain_requested ? "false" : "true",
        drain_requested && !control_failed && !a.live && text_connection < 0 && !model_loading && !model_placing && !park_requested ? "true" : "false");
    n+=control_models_snapshot(json+n,BODY_BYTES-n);
    n += scnprintf(json + n, BODY_BYTES - n,
        "],\"objects\":%llu,"
        "\"object_kinds\":[\"tensor\",\"kv\",\"expert\",\"gradient\",\"program\"],"
        "\"bytes\":{", objects);
    static const char *const tiers[] = {"ram", "vram", "disk"};
    for (unsigned tier = 0; tier < 3; tier++) {
        n += scnprintf(json+n, BODY_BYTES-n, "%s\"%s\":[", tier ? "," : "", tiers[tier]);
        for (unsigned kind = 0; kind < 5; kind++)
            n += scnprintf(json+n, BODY_BYTES-n, "%s%llu", kind ? "," : "", bytes[tier*5+kind]);
        n += scnprintf(json+n, BODY_BYTES-n, "]");
    }
    n += scnprintf(json+n, BODY_BYTES-n,
        "},\"free_bytes\":{\"ram\":%llu,\"vram\":%llu},\"step_time_ns\":{\"upper_bounds\":[100000,500000,1000000,5000000,10000000,"
        "50000000,100000000,null],\"counts\":[",mos_role_memory_free_bytes(),mos_role_memory_free_vram_bytes());
    for (unsigned i = 0; i < ARRAY_SIZE(step_histogram); i++)
        n += scnprintf(json+n, BODY_BYTES-n, "%s%llu", i ? "," : "", step_histogram[i]);
    n += scnprintf(json+n, BODY_BYTES-n, "]},\"cores\":[");
    int helper = mos_owner_text_core();
    for (unsigned cpu = 0; cpu < role_cpus; cpu++)
        n += scnprintf(json+n, BODY_BYTES-n, "%s{\"id\":%u,\"role\":\"%s\",\"idle\":%s}",
            cpu ? "," : "", cpu, cpu == 0 ? "owner" : (int)cpu == helper ? "text" : "worker",
            cpu && role_cpu_done(cpu) ? "true" : "false");
    n += scnprintf(json+n, BODY_BYTES-n, "],\"activation_pending\":%s,\"instance_profiles\":[",mos_copy_activation_pending()?"true":"false");
    struct mos_instance_info info;u64 after=0;bool comma=false;
    while(mos_instance_next(after,&info)>0) {
        u64 values[MOS_PROFILE_WORDS]={};
        int rc=mos_instance_profile(info.id,2,values);
        n += scnprintf(json+n, BODY_BYTES-n,
            "%s{\"instance\":%llu,\"image\":%llu,\"state\":%llu,\"profile_status\":%d",
            comma?",":"",info.id,info.image,info.state,rc);
        n+=control_instance_snapshot(json+n,BODY_BYTES-n,info.id);
        n+=scnprintf(json+n,BODY_BYTES-n,",\"engine_profile\":[");
        for(unsigned word=0;word<ARRAY_SIZE(values);word++)
            n += scnprintf(json+n, BODY_BYTES-n, "%s%llu",word?",":"",values[word]);
        n += scnprintf(json+n, BODY_BYTES-n, "]");
        static u64 routed[64], cpu[64], moves[3];
        int layers=mos_instance_layer_routes(info.id,routed,cpu,ARRAY_SIZE(routed),moves);
        if(layers>0)
            n += scnprintf(json+n, BODY_BYTES-n, ",\"tier_moves\":[%llu,%llu,%llu]",moves[0],moves[1],moves[2]);
        for(int list=0;layers>0&&list<2;list++) {
            n += scnprintf(json+n, BODY_BYTES-n, list?"],\"layer_cpu\":[":",\"layer_routed\":[");
            for(int i=0;i<layers;i++)
                n += scnprintf(json+n, BODY_BYTES-n, "%s%llu",i?",":"",list?cpu[i]:routed[i]);
            if(list)n += scnprintf(json+n, BODY_BYTES-n, "]");
        }
        n += scnprintf(json+n, BODY_BYTES-n, "}");
        after=info.id;comma=true;
    }
    scnprintf(json+n, BODY_BYTES-n, "]}");
    control_response(index, status, json);
}
static void control_activation(unsigned index,const struct mos_copy_activation *op) {
    char *json=clients[index].body;
    scnprintf(json,BODY_BYTES,
        "{\"operation\":%llu,\"kind\":\"native_copy\",\"image\":%llu,\"source\":%llu,\"state\":\"%s\","
        "\"target_state\":\"%s\",\"status\":%d,\"instance\":%llu,\"retained_context\":%s,\"retained_instance\":%s,\"started_ns\":%llu,\"finished_ns\":%llu}",
        op->id,op->image,op->source,op->done?(op->status?"failed":op->target_retained?"retained":"ready"):"loading",
        op->target_retained?"retained":"ready",op->status,op->instance,op->context?"true":"false",op->status&&op->instance?"true":"false",op->started,op->finished);
    control_response(index,op->done?(op->status?503:200):202,json);
}
static void poll_control(void) {
    poll_flash_control();
    poll_native_copies();
    mos_copy_activation_progress();
    if (control_failed) return;
    if (unload_requested && default_drained()) {
        int rc = mos_stop();
        int stopped = rc;
        if (!rc) rc = role_model_image_release();
        unload_requested = false;
        if (rc) {
            pr_err("ROLE_MODEL_UNLOAD_FAIL stop=%d release=%d\n", stopped, rc);
            control_failed = true;
        }
    }
    if (park_requested && default_drained()) {
        int rc = mos_park(); park_requested = false;
        if (rc) { control_failed = true; return; }
        model_placing = true;
    }
    if (model_placing) {
        int rc = mos_placement_poll();
        if (!rc) return;
        model_placing = false;
        if (rc < 0) { control_failed = true; return; }
        u64 state[3]; mos_management(state);
        if (state[0] == 1) drain_requested = false;
    }
    if (model_loading) {
        int rc = role_model_image_poll();
        if (!rc) return;
        if (rc > 0) rc = mos_reload();
        if (!rc && mos_engine_prefix_start) rc = mos_engine_prefix_start();
        model_loading = false;
        if (rc) control_failed = true;
        else drain_requested = false;
    }
}
/* Run after this pass's HTTP receive/admission so a just-arrived routed
 * Request is protected before any timed quiesce. Nothing here polls a fence. */
static void poll_idle_models(u64 now) {
    bool placing=any_placement() || mos_copy_activation_pending();
    for(struct mos_idle_policy *p=idle_policies;p;p=p->next) {
        struct mos_instance_info info;u64 after=0;bool found=false;
        while(mos_instance_next(after,&info)>0) {
            after=info.id;if(info.id==p->instance){found=true;break;}
        }
        u64 http[3];http_waiting_for(p->instance,http);
        bool is_default=p->instance==mos_instance_default();
        bool unavailable=is_default?(control_failed||drain_requested||unload_requested||model_loading||park_requested||model_placing):copy_control_failed;
        if(found && info.state==1)mos_idle_ready_observed(p,now);
        bool ready=found && mos_instance_is_native(info.id) && info.state==1 && !unavailable;
        bool busy=(found && info.live) || http[1];
        if(!mos_idle_observe(p,now,ready,busy,placing||http[2]))continue;
        int rc=mos_quiesce_for(p->instance);
        p->deadline=0;p->observing=false;p->status=rc;
        if(!rc) {
            p->parks++;
            if(is_default){drain_requested=true;park_requested=true;}
        }
        /* One timed retirement post per owner pass; existing lifecycle
         * polling serializes its placement with the inherited channels. */
        return;
    }
}
static void control(unsigned index) {
    char *head = clients[index].header;
    u64 m[3]; mos_management(m);
    if (!strncmp(head, "GET /modelos/control/stats ", 27)) {
        control_stats(index, 200); return;
    }
    if(!strncmp(head,"GET /modelos/control/native-images ",sizeof("GET /modelos/control/native-images ")-1)) {
        char *json=clients[index].body;int n=scnprintf(json,BODY_BYTES,"{\"native_sources\":[");
        u32 after=0;u64 descriptor[3];bool comma=false;int rc;
        while((rc=role_native_image_source_next(after,descriptor))>0) {
            n+=scnprintf(json+n,BODY_BYTES-n,"%s{\"source\":%u,\"slot\":%llu,\"device\":%llu,\"bytes\":%llu}",
                comma?",":"",rc,descriptor[0],descriptor[1],descriptor[2]);
            after=rc;comma=true;
        }
        scnprintf(json+n,BODY_BYTES-n,"],\"status\":%d}",rc);
        control_response(index,rc<0?503:200,json);return;
    }
    static const char cache_path[]="POST /modelos/control/cache/";
    if(!strncmp(head,cache_path,sizeof(cache_path)-1)) {
        const char *tail=head+sizeof(cache_path)-1;
        if(tail[0]!='v'||tail[1]!='d'||tail[2]<'a'||tail[2]>'h'||tail[3]!=' ') {
            control_response(index,400,"{\"error\":\"expected cache device vdX\"}");return;
        }
        if(any_flight()||any_placement()||model_loading||flash_loading) {
            control_response(index,409,"{\"error\":\"cache admission needs drained placement and requests\"}");return;
        }
        char name[10]="cache-vda";name[8]=tail[2];
        int rc=mos_role_cache_open(name);char *json=clients[index].body;
        scnprintf(json,BODY_BYTES,"{\"status\":%d,\"bytes\":%llu}",rc,mos_role_cache_bytes());
        control_response(index,rc?503:200,json);return;
    }
    static const char retained_path[]="POST /modelos/control/copies/retain";
    if(!strncmp(head,retained_path,sizeof(retained_path)-1)) {
        const char *suffix=head+sizeof(retained_path)-1,*tail;u64 source=0;
        if(*suffix!=' ' && (*suffix!='/' || mos_http_instance_id(suffix+1,&tail,&source) || *tail!=' ')) {
            control_response(index,404,"{\"error\":\"unknown retained source\"}");return;
        }
        struct mos_copy_activation *op=NULL;
        int rc=mos_copy_activation_post_retained(source,&op);
        if(op){control_activation(index,op);return;}
        control_response(index,rc==-EBUSY?409:503,"{\"error\":\"retained creation could not be posted\"}");return;
    }
    static const char source_post_path[]="POST /modelos/control/copies/post/";
    if(!strncmp(head,source_post_path,sizeof(source_post_path)-1)) {
        const char *tail;u64 source;struct mos_copy_activation *op=NULL;
        if(mos_http_instance_id(head+sizeof(source_post_path)-1,&tail,&source)||*tail!=' ') {
            control_response(index,404,"{\"error\":\"unknown native source\"}");return;
        }
        int rc=mos_copy_activation_post_source(source,&op);
        if(op){control_activation(index,op);return;}
        control_response(index,rc==-EBUSY?409:503,"{\"error\":\"source activation could not be posted\"}");return;
    }
    if(!strncmp(head,"POST /modelos/control/copies/post ",sizeof("POST /modelos/control/copies/post ")-1)) {
        struct mos_copy_activation *op=NULL;
        int rc=mos_copy_activation_post(&op);
        if(op){control_activation(index,op);return;}
        control_response(index,rc==-EBUSY?409:503,"{\"error\":\"copy activation could not be posted\"}");return;
    }
    static const char load_path[]="GET /modelos/control/loads/";
    if(!strncmp(head,load_path,sizeof(load_path)-1)) {
        const char *tail;u64 id;
        if(mos_http_instance_id(head+sizeof(load_path)-1,&tail,&id)||*tail!=' ') {
            control_response(index,404,"{\"error\":\"unknown activation operation\"}");return;
        }
        struct mos_copy_activation *op=mos_copy_activation_find(id);
        if(!op){control_response(index,404,"{\"error\":\"unknown activation operation\"}");return;}
        control_activation(index,op);return;
    }
    if(!strncmp(head,"POST /modelos/control/copies/new ",sizeof("POST /modelos/control/copies/new ")-1)) {
        if(mos_copy_activation_pending()||copy_control_failed||copy_failed_context||text_connection>=0||any_flight()) {
            control_response(index,409,"{\"error\":\"copy activation needs drained Instances\"}");return;
        }
        struct mos_instance_info info;u64 after=0;bool busy=false;
        while(mos_instance_next(after,&info)>0){after=info.id;if(info.live)busy=true;}
        if(busy){control_response(index,409,"{\"error\":\"copy activation needs drained Instances\"}");return;}
        struct engine_instance *context=NULL;u64 id=0;
        int rc=mos_engine_native_copy(&context);
        if(!rc)rc=mos_instance_adopt(mos_engine_instance_image(context),context,0,&id);
        if(rc) {
            if(context&&mos_engine_instance_unload(context))copy_failed_context=context;
            char *json=clients[index].body;
            scnprintf(json,BODY_BYTES,"{\"error\":\"native copy activation failed\",\"status\":%d,\"retained_context\":%s}",rc,copy_failed_context?"true":"false");
            control_response(index,503,json);return;
        }
        char *json=clients[index].body;
        scnprintf(json,BODY_BYTES,"{\"instance\":%llu,\"image\":%llu,\"state\":\"ready\",\"private_kv\":true}",id,mos_engine_instance_image(context));
        control_response(index,200,json);return;
    }
    static const char copy_path[]="POST /modelos/control/copies/";
    if(!strncmp(head,copy_path,sizeof(copy_path)-1)) {
        const char *tail;u64 id;struct mos_instance_info info;
        if(mos_http_instance_id(head+sizeof(copy_path)-1,&tail,&id)||*tail!='/'||!native_copy_info(id,&info)) {
            control_response(index,404,"{\"error\":\"unknown native copy\"}");return;
        }
        if(mos_copy_activation_owns(id)){control_response(index,409,"{\"error\":\"initial residency is pending\"}");return;}
        int rc=-EINVAL;
        if(!strncmp(tail,"/park ",6)) {
            if(info.state==5||info.state==2||info.state==7)rc=0;
            else if(info.state==1)rc=mos_quiesce_for(id);
        } else if(!strncmp(tail,"/wake ",6)) {
            if(info.state==1||info.state==6)rc=0;
            else if(info.state==5)rc=mos_activate_for(id);
        } else if(!strncmp(tail,"/unload ",8)) {
            if(info.state==5||info.state==3){rc=mos_stop_for(id);if(!rc)rc=owner_instance_destroy(id);}
        }
        if(rc){control_response(index,409,"{\"error\":\"native copy transition rejected\"}");return;}
        poll_native_copies();control_stats(index,202);return;
    }
    static const char idle_path[]="POST /modelos/control/idle/";
    if(!strncmp(head,idle_path,sizeof(idle_path)-1)) {
        const char *tail,*end;u64 id,after=0;struct mos_instance_info info;bool found=false;
        if(mos_http_instance_id(head+sizeof(idle_path)-1,&tail,&id)||*tail!='/') {
            control_response(index,400,"{\"error\":\"expected Instance and idle nanoseconds\"}");return;
        }
        const char *value=tail+1;int rc;
        if(value[0]=='0' && value[1]==' '){end=value+1;rc=0;}
        else rc=mos_http_instance_id(value,&end,&after);
        if(rc || *end!=' ') {control_response(index,400,"{\"error\":\"invalid idle nanoseconds\"}");return;}
        u64 at=0;while(mos_instance_next(at,&info)>0) {
            at=info.id;if(info.id==id && info.state && mos_instance_is_native(info.id)){found=true;break;}
        }
        if(!found){control_response(index,404,"{\"error\":\"unknown native Instance\"}");return;}
        rc=mos_idle_configure(id,after,ktime_get_ns());
        if(rc){control_response(index,503,"{\"error\":\"idle policy allocation failed\"}");return;}
        control_stats(index,200);return;
    }
    /* POST /modelos/control/policy/INSTANCE/knob/NAME/VALUE sets one field of
     * the Instance's policy table: the mechanism reads the field, never a kind. */
    static const char knob_path[]="POST /modelos/control/policy/";
    if (!strncmp(head,knob_path,sizeof(knob_path)-1) && strstr(head,"/knob/")) {
        char *start=head+sizeof(knob_path)-1,*slash=strchr(start,'/');
        u64 instance=0;u32 knob=0;u64 value=0;int rc=-EINVAL;bool neg=false;
        if(!slash){control_response(index,400,"{\"error\":\"expected Instance ID\"}");return;}
        rc=start==slash?-EINVAL:0;
        for(char *digit=start;digit<slash&&!rc;digit++) {
            if(*digit<'0'||*digit>'9'||instance>(~0ULL-(*digit-'0'))/10)rc=-EINVAL;
            else instance=instance*10+(*digit-'0');
        }
        /* /policy/INSTANCE/knob/NAME/VALUE: the name runs to the next '/'. */
        static const struct {const char *name;u32 knob;} names[]={
            {"cpu_share",MOS_POLICY_KNOB_CPU_SHARE},{"cpu_wave",MOS_POLICY_KNOB_CPU_WAVE},
            {"copy_channel",MOS_POLICY_KNOB_COPY_CHANNEL},{"interval",MOS_POLICY_KNOB_INTERVAL},
            {"interval_slots",MOS_POLICY_KNOB_INTERVAL_SLOTS},{"swap_budget",MOS_POLICY_KNOB_SWAP_BUDGET},
            {"move_limit",MOS_POLICY_KNOB_MOVE_LIMIT},{"tier_floor",MOS_POLICY_KNOB_TIER_FLOOR},
            {"resident_prefix",MOS_POLICY_KNOB_RESIDENT_PREFIX}};
        char *namep=strncmp(slash+1,"knob/",5)?NULL:slash+6;
        char *valp=namep?strchr(namep,'/'):NULL;
        if(!rc&&(!valp||valp==namep))rc=-EINVAL;
        if(!rc) {
            unsigned n=0;size_t len=(size_t)(valp-namep);
            for(;n<ARRAY_SIZE(names);n++) {
                size_t have=0;while(names[n].name[have]&&have<32)have++;
                if(have==len&&!strncmp(namep,names[n].name,len)){knob=names[n].knob;break;}
            }
            if(n==ARRAY_SIZE(names))rc=-EINVAL;
        }
        if(!rc) {
            char *p=valp+1;
            if(*p=='-'){neg=true;p++;}
            if(*p<'0'||*p>'9')rc=-EINVAL;
            for(;!rc&&*p>='0'&&*p<='9';p++) {
                u64 digit=(u64)(*p-'0');
                if(value>(~0ULL-digit)/10)rc=-EINVAL;else value=value*10+digit;
            }
            if(!rc&&*p!=' '&&*p!='\r'&&*p!='\n')rc=-EINVAL;
            if(neg)value=(u64)(-(s64)value);
        }
        if(rc){control_response(index,400,"{\"error\":\"expected Instance ID, knob name and value\"}");return;}
        rc=mos_instance_policy_knob(instance,knob,value);
        char *json=clients[index].body;
        if(rc)scnprintf(json,BODY_BYTES,"{\"error\":\"policy knob change failed\",\"status\":%d}",rc);
        else scnprintf(json,BODY_BYTES,"{\"instance\":%llu,\"knob\":%u,\"value\":%llu}",instance,knob,value);
        control_response(index,rc?409:200,json);return;
    }
    static const char policy_path[]="POST /modelos/control/policy/";
    if (!strncmp(head,policy_path,sizeof(policy_path)-1)) {
        char *start=head+sizeof(policy_path)-1,*slash=strchr(start,'/');
        u64 instance;int rc=-EINVAL;u32 kind=0;const char *name=NULL;
        if(slash) {
            instance=0;rc=start==slash?-EINVAL:0;
            for(char *digit=start;digit<slash&&!rc;digit++) {
                if(*digit<'0'||*digit>'9'||instance>(~0ULL-(*digit-'0'))/10)rc=-EINVAL;
                else instance=instance*10+(*digit-'0');
            }
            if(!strncmp(slash+1,"frequency ",10)){kind=MOS_POLICY_FREQUENCY;name="frequency";}
            else if(!strncmp(slash+1,"lru ",4)){kind=MOS_POLICY_LRU;name="lru";}
            else if(!strncmp(slash+1,"static ",7)){kind=MOS_POLICY_STATIC;name="static";}
            else if(!strncmp(slash+1,"strata ",7)){kind=MOS_POLICY_STRATA;name="strata";}
        }
        if(rc||!name){control_response(index,400,"{\"error\":\"expected Instance ID and frequency, lru, static or strata\"}");return;}
        rc=mos_instance_policy(instance,kind);
        char *json=clients[index].body;
        if(rc)scnprintf(json,BODY_BYTES,"{\"error\":\"placement policy change failed\",\"status\":%d}",rc);
        else {
            u64 knobs[9]={0};
            if(!mos_instance_policy_get(instance,knobs,9))
                scnprintf(json,BODY_BYTES,"{\"instance\":%llu,\"policy\":\"%s\","
                 "\"knobs\":{\"cpu_share_permille\":%llu,\"cpu_task_wave\":%llu,\"use_copy_channel\":%llu,"
                 "\"tier_interval\":%llu,\"tier_interval_slots\":%llu,\"swap_budget\":%llu,"
                 "\"move_limit\":%llu,\"tier_floor\":%llu,\"resident_prefix\":%llu}}",
                 instance,name,knobs[0],knobs[1],knobs[2],knobs[3],knobs[4],knobs[5],knobs[6],knobs[7],knobs[8]);
            else scnprintf(json,BODY_BYTES,"{\"instance\":%llu,\"policy\":\"%s\"}",instance,name);
        }
        control_response(index,rc?409:200,json);return;
    }
    if (!strncmp(head,"POST /modelos/control/load/Qwen3.8-Flash-Next ",sizeof("POST /modelos/control/load/Qwen3.8-Flash-Next ")-1)) {
        if (flash_failed) {control_response(index,503,"{\"error\":\"Flash activation retained after failure\"}");return;}
        if (!role_has_gpu) {control_response(index,503,"{\"error\":\"GPU unavailable\"}");return;}
        int rc=0;
        if (!flash_instance && !flash_loading) rc=mos_engine_image_post(MOS_IMAGE_GRAPH,&flash_loading);
        else if (flash_instance && flash_state()==5 && !flash_placing) {
            rc=mos_activate_for(flash_instance);if(!rc)flash_placing=true;
        }
        if (rc) {flash_failed=true;control_response(index,503,"{\"error\":\"Flash Image activation failed\"}");return;}
        control_stats(index,flash_instance&&flash_state()==1&&!flash_park_requested?200:202);return;
    }
    if (!strncmp(head,"POST /modelos/control/park/Qwen3.8-Flash-Next ",sizeof("POST /modelos/control/park/Qwen3.8-Flash-Next ")-1)) {
        if (!flash_instance || flash_failed || flash_loading || flash_unload) {
            control_response(index,409,"{\"error\":\"Flash is not resident\"}");return;
        }
        if (flash_state()==5) {control_stats(index,200);return;}
        if (flash_park_requested||flash_placing) {control_stats(index,202);return;}
        int rc=mos_quiesce_for(flash_instance);
        if (rc) {control_response(index,409,"{\"error\":\"Flash cannot quiesce\"}");return;}
        flash_park_requested=true;control_stats(index,202);return;
    }
    if (!strncmp(head,"POST /modelos/control/unload/Qwen3.8-Flash-Next ",sizeof("POST /modelos/control/unload/Qwen3.8-Flash-Next ")-1)) {
        if (flash_loading||flash_failed) {control_response(index,409,"{\"error\":\"Flash activation not ready\"}");return;}
        if (flash_instance) {
            int rc=flash_state()==5?0:mos_quiesce_for(flash_instance);
            if (rc) {control_response(index,409,"{\"error\":\"Flash cannot quiesce\"}");return;}
            flash_unload=true;
        }
        control_response(index,flash_instance?202:200,"{\"model\":\"Qwen3.8-Flash-Next\",\"state\":\"unloading\"}");return;
    }
    if (control_failed) {
        control_response(index, 503, "{\"error\":\"model failed; recovery required\"}"); return;
    }
    if (!strncmp(head, "POST /modelos/control/park ", 27)) {
        if (!role_has_gpu || model_loading || unload_requested || model_placing || m[0] == 0) {
            control_response(index, 409, "{\"error\":\"model cannot park now\"}"); return;
        }
        if (m[0] == 5) { control_stats(index, 200); return; }
        int rc = mos_quiesce();
        if (rc) { control_response(index, 409, "{\"error\":\"model cannot quiesce\"}"); return; }
        drain_requested = true; park_requested = true;
        poll_control(); control_stats(index, 202); return;
    }
    if (!strncmp(head, "POST /modelos/control/drain ", 28) ||
        !strncmp(head, "POST /modelos/control/unload ", 29)) {
        bool unload = !strncmp(head, "POST /modelos/control/unload ", 29);
        if (model_loading || model_placing || park_requested) {
            control_response(index, 409, "{\"error\":\"model loading\"}"); return;
        }
        if (m[0] == 0) { control_stats(index, 200); return; }
        int rc = mos_quiesce();
        if (rc) { control_response(index, 409, "{\"error\":\"model cannot quiesce\"}"); return; }
        drain_requested = true;
        unload_requested |= unload;
        poll_control();
        control_stats(index, default_drained() ? 200 : 202);
    } else if (!strncmp(head, "POST /modelos/control/load ", 27)) {
        if (model_loading || model_placing) { control_stats(index, 202); return; }
        if (park_requested) { control_response(index, 409, "{\"error\":\"parking not complete\"}"); return; }
        if (m[0] == 5) {
            int rc = mos_activate();
            if (rc) { control_failed = true; control_stats(index, 503); return; }
            model_placing = true; control_stats(index, 202); return;
        }
        if (m[0] == 1 && !unload_requested) { control_stats(index, 200); return; }
        if (m[0] != 0 || unload_requested || text_connection >= 0) {
            control_response(index, 409, "{\"error\":\"unload must finish before load\"}"); return;
        }
        int rc = role_model_image_post();
        if (rc) {
            control_failed=true;char *json=clients[index].body;
            scnprintf(json,BODY_BYTES,"{\"error\":\"Image Move failed; recovery required\",\"status\":%d}",rc);
            control_response(index,503,json);return;
        }
        model_loading = true;
        control_stats(index, 202);
    } else control_response(index, 404, "{\"error\":\"unknown control operation\"}");
}
static int parse_header(unsigned index) {
    struct owner_connection *c = &clients[index];
    char *head = c->header, *end = strstr(head, "\r\n\r\n");
    if (!end)
        return c->have == HEAD_BYTES ? -EINVAL : 0;
    size_t header = end - head + 4;
    if (!strncmp(head, "GET /modelos/control/", 21) ||
        !strncmp(head, "POST /modelos/control/", 22)) {
        /* A control accepts no body. Validate framing before mutating state,
         * then preserve any pipelined next request just like /generate. */
        bool length_seen = false;
        for (char *line = strstr(head, "\r\n"); line && line < end;) {
            line += 2;
            char *next = strstr(line, "\r\n");
            if (!next) break;
            bool bad = !strncasecmp(line, "Transfer-Encoding:", 18);
            if (!strncasecmp(line, "Content-Length:", 15)) {
                bad |= length_seen; length_seen = true;
                char *at = line + 15;
                while (at < next && (*at == ' ' || *at == '\t')) at++;
                bad |= at == next;
                for (; at < next; at++) bad |= *at != '0';
            }
            if (bad) {
                c->read_eof = true;
                control_response(index, 400, "{\"error\":\"control requires an empty body\"}");
                return 1;
            }
            line = next;
        }
        unsigned pending = c->have - header;
        control(index);
        c->pipeline_have = pending;
        if (pending) memmove(c->header, head + header, pending);
        return 1;
    }
    bool generate=!strncmp(head,"POST /generate ",15);
    c->instance=0;
    if(!strncmp(head,"POST /generate/",15)) {
        const char *tail;u64 id;struct mos_instance_info info;bool found=false;
        if(mos_http_instance_id(head+15,&tail,&id)||*tail!=' ')return -EINVAL;
        u64 after=0;
        while(mos_instance_next(after,&info)>0) {
            after=info.id;
            if(info.id==id && mos_instance_is_native(info.id) &&
               (info.state==1 || (info.state>=2 && info.state<=7 && info.state!=4))) {
                /* Default hard drain/unload stays closed. Retained/default
                 * restore and copy parking may queue a routed wake Request. */
                if(id==mos_instance_default() && (unload_requested || model_loading || control_failed ||
                   ((info.state==2 || info.state==3) && drain_requested)))break;
                found=true;break;
            }
        }
        if(!found)return -EINVAL;
        c->instance=id;c->wake_requested=info.state!=1;generate=true;
    }
    if (!generate) {
        if (!strncmp(head, "POST /modelos_gpu_path/", sizeof("POST /modelos_gpu_path/")-1)) {
            const char *path=head+sizeof("POST /modelos_gpu_path/")-1;u32 mode;
            if(!strncmp(path,"auto ",5))mode=0;
            else if(!strncmp(path,"captured ",9))mode=1;
            else if(!strncmp(path,"native ",7))mode=2;
            else return -EINVAL;
            int rc=mos_engine_path(mode);if(rc)return rc;
            response(index,"{}");
        } else if (!strncmp(head, "POST /modelos_profile/reset ", 28) ||
                   !strncmp(head, "POST /modelos_profile/kernels ", 30)) {
            /* kernels: the same reset, and native Steps also stamp each
             * kernel's completion until the next reset (a diagnostic). */
            if (reset_timers(head[22] == 'k' ? 3 : 1))
                return -EBUSY;
            response(index, "{}");
        } else if (!strncmp(head, "GET /modelos_stats ", 19)) {
            struct mos_accounting a;
            struct mos_prefix_stats p;
            mos_stats(&a);
            mos_prefix_stats(&p);
            u64 engine[MOS_PROFILE_WORDS] = {}, text[9] = {};
            if(engine_profiles(2, engine))return -EIO;
            bool text_available = !mos_owner_text_profile(2, text);
            char json[4096];
            int length = scnprintf(
                json, sizeof(json),
                "{\"live\":%llu,\"admitted\":%llu,\"released\":%llu,\"steps\":%llu,\"prefix_"
                "hits\":"
                "%llu,\"prefix_publishes\":%llu,\"prefix_skipped_tokens\":%llu,"
                "\"cancellations\":%"
                "llu,\"max_poll_gap_ns\":%llu,\"max_finish_to_post_ns\":%llu,\"max_"
                "completion_to_"
                "post_bound_ns\":%llu,\"max_busy_poll_ns\":%llu,\"max_encode_ns\":%llu,\"max_"
                "busy_"
                "encode_ns\":%llu,\"max_busy_encode_bytes\":%u,\"max_event_ns\":%llu,\"max_"
                "busy_"
                "event_ns\":%llu,\"max_net_poll_ns\":%llu,\"max_post_ns\":%llu,"
                "\"profile_loops\":%llu,\"profile_tokens\":%llu,\"text_profile_available\":%"
                "u,\"profile_output_batches\":%llu,\"profile_events\":%llu,"
                "\"profile_flushes\":%llu,"
                "\"encode_overlap_events\":%llu,\"encode_overlap_releases\":%llu,"
                "\"connections\":%u,\"idle_released\":%llu,\"request_to_first_token_ns\":%llu,"
                "\"owner_ns\":[",
                a.live, a.admitted, a.released, a.steps, p.hits, p.publishes,
                p.skipped_tokens, cancellations, max_poll_gap_ns, max_finish_to_post_ns,
                max_completion_to_post_bound_ns, max_busy_poll_ns, max_encode_ns,
                max_busy_encode_ns, max_busy_encode_bytes, max_event_ns, max_busy_event_ns,
                max_net_poll_ns, max_post_ns, profile_loops, profile_tokens, text_available,
                profile_output_batches, profile_events, profile_flushes,
                encode_overlap_events, encode_overlap_releases, connections, idle_released,
                profile_first_token_ns ? profile_first_token_ns - profile_request_ns : 0);
            for (unsigned i = 0; i < PROFILE_STAGES; i++)
                length += scnprintf(json + length, sizeof(json) - length, "%s%llu",
                                    i ? "," : "", profile_ns[i]);
            u64 net[35];
            int net_values = mos_net_diagnostics(net, ARRAY_SIZE(net), 0);
            length += scnprintf(json + length, sizeof(json) - length, "],\"tcp_full\":[");
            for (int i = 0; i < net_values; i++)
                length += scnprintf(json + length, sizeof(json) - length, "%s%llu", i ? "," : "", net[i]);
            length += scnprintf(json + length, sizeof(json) - length, "],\"http_full\":[");
            for (unsigned i = 0; i < ARRAY_SIZE(full_http); i++)
                length += scnprintf(json + length, sizeof(json) - length, "%s%u", i ? "," : "", full_http[i]);
            length +=
                scnprintf(json + length, sizeof(json) - length, "],\"engine_profile\":[");
            for (unsigned i = 0; i < ARRAY_SIZE(engine); i++)
                length += scnprintf(json + length, sizeof(json) - length, "%s%llu",
                                    i ? "," : "", engine[i]);
            length += scnprintf(json + length, sizeof(json) - length, "],\"text_profile\":[");
            for (unsigned i = 0; i < ARRAY_SIZE(text); i++)
                length += scnprintf(json + length, sizeof(json) - length, "%s%llu",
                                    i ? "," : "", text[i]);
            scnprintf(json + length, sizeof(json) - length, "]}");
            response(index, json);
        } else if (!strncmp(head, "GET /v1/models ", 15)) {
            char *json = c->body;
            int n = scnprintf(json, BODY_BYTES,
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"modelos\"}",
                default_model_name());
            if (role_has_gpu && flash_instance && flash_state()==1 && !flash_unload && !flash_park_requested)
                n += scnprintf(json+n, BODY_BYTES-n,
                    ",{\"id\":\"Qwen3.8-Flash-Next\",\"object\":\"model\",\"owned_by\":\"modelos\"}");
            scnprintf(json+n, BODY_BYTES-n, "]}");
            response(index, json);
        } else if (!strncmp(head, "POST /flush_cache ", 18)) {
            if (mos_prefix_flush())
                return -EBUSY;
            response(index, "{}");
        } else
            response(index, !strncmp(head, "GET /server_info ", 17)
                                ? "{\"internal_states\":[]}"
                                : "{}");
        return 1;
    }
    bool found = false;
    for (char *line = strstr(head, "\r\n"); line && line < head + header - 2;) {
        line += 2;
        char *e = strstr(line, "\r\n");
        if (!e)
            return -EINVAL;
        if (e - line >= 15 && !strncasecmp(line, "Content-Length:", 15)) {
            if (found)
                return -EINVAL;
            found = true;
            char *at = line + 15;
            while (at < e && (*at == ' ' || *at == '\t'))
                at++;
            if (at == e)
                return -EINVAL;
            for (; at < e; at++) {
                if (*at < '0' || *at > '9' || c->length > BODY_BYTES / 10)
                    return -EINVAL;
                c->length = c->length * 10 + *at - '0';
            }
        }
        if (e == line)
            break;
        line = e;
    }
    if (!found || !c->length || c->length > BODY_BYTES)
        return -EINVAL;
    c->body_have = min_t(size_t, c->have - header, c->length);
    memcpy(c->body, head + header, c->body_have);
    c->pipeline_have = c->have - header - c->body_have;
    if (c->pipeline_have)
        memmove(c->header, head + header + c->body_have, c->pipeline_have);
    c->arrival = ++arrivals;
    c->phase = c->body_have == c->length ? PARSE : BODY;
    return 1;
}
static int reject_admission(struct owner_connection *c) {
    for (unsigned j = 0; j < c->count; j++) {
        mos_owner_text_drop_for(c->text,c->ids[j]);
    }
    static const char body[] = "{\"error\":\"batch exceeds model admission capacity\"}";
    c->tx_have =
        scnprintf(c->tx, sizeof(c->tx),
                  "HTTP/1.1 413 Content Too Large\r\nContent-Type: application/json\r\n"
                  "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                  sizeof(body) - 1, body);
    c->tx_sent = 0;
    c->phase = RESPONSE;
    c->tx_final = c->read_eof = true;
    c->count = c->pipeline_have = 0;
    return 1;
}
static int finish_body(unsigned index, int bytes) {
    struct owner_connection *c = &clients[index];
    if (bytes < 16)
        return bytes;
    u32 *wire = c->wire;
    if (wire[0] != 0x31534f4d || wire[1] != 9 || wire[2] != (unsigned)bytes - 16 ||
        !wire[3] || wire[3] > OWNER_BATCH)
        return -EINVAL;
    if (wire[3] > mos_admission_capacity_for(c->instance))
        return -EMSGSIZE;
    size_t available=c->text?mos_text_model_http_available(c->text):mos_text_http_available();
    if (available < wire[3])
        return -EAGAIN;
    int adopted=c->text?mos_text_model_http_adopt(c->text,wire,bytes):mos_text_http_adopt(wire,bytes);
    if (adopted<0)
        return adopted;
    c->count = wire[3];
    unsigned at = 4;
    for (unsigned j = 0; j < c->count; j++) {
        if (at + 3 > (unsigned)bytes / 4)
            return -EINVAL;
        unsigned id = wire[at], tokens = wire[at + 1];
        if (!id || id > OWNER_REQUESTS || !tokens ||
            tokens > (unsigned)bytes / 4 - at - 3 || request_slot(c->instance,c->session,id))
            return -EINVAL;
        c->ids[j] = id;
        at += 3 + tokens;
    }
    if (at != (unsigned)bytes / 4)
        return -EINVAL;
    c->phase = ADMIT;
    return 0;
}
static void poll_text(void) {
    if (text_connection >= 0) {
        int bytes;
        if (!mos_owner_text_poll_open(&bytes))
            return;
        unsigned index = text_connection;
        struct owner_connection *c = &clients[index];
        text_connection = -1;
        if(c->instance) {if(mos_owner_text_image()!=1)bytes=-EINVAL;}
        else c->instance=mos_owner_text_image()==2?flash_instance:mos_instance_default();
        c->text=mos_instance_text(c->instance);
        u64 elapsed = text_started ? ktime_get_ns() - text_started : 0;
        if (text_started)
            max_encode_ns = max(max_encode_ns, elapsed);
        if (text_started && text_started_busy && elapsed > max_busy_encode_ns) {
            max_busy_encode_ns = elapsed;
            max_busy_encode_bytes = c->length;
        }
        c->wire_bytes=bytes;
        c->phase=ADOPT;
    }
    /* A full Model decoder table is backpressure. Keep its encoded wire on
     * this connection, leaving the encoder port free for every other Model.
     * Waiters adopt in arrival order: a Model's oldest waiter that does not
     * fit holds that Model's younger waiters for this pass, so a freed entry
     * goes to the longest wait instead of the lowest connection index.
     * Retirement controls run after this poll and may not invalidate a waiter. */
    u64 pass=++adoption_passes;
    for(;;) {
        int oldest=-1;
        for(unsigned i=0;i<connections;i++) {
            struct owner_connection *w=&clients[i];
            if(w->used&&w->phase==ADOPT&&w->adopt_held!=pass&&
               (oldest<0||w->arrival<clients[oldest].arrival))
                oldest=i;
        }
        if(oldest<0)break;
        unsigned index=oldest;
        struct owner_connection *c=&clients[index];
        c->adopt_held=pass;
        if((c->instance==mos_instance_default()&&drain_requested)||
           (c->instance==flash_instance&&(flash_unload||flash_park_requested||flash_placing))) {
            refuse(index);continue;
        }
        int status=finish_body(index,c->wire_bytes);
        if(status==-EAGAIN) {
            for(unsigned i=0;i<connections;i++)
                if(clients[i].used&&clients[i].phase==ADOPT&&clients[i].text==c->text)
                    clients[i].adopt_held=pass;
            continue;
        }
        if(status==-EMSGSIZE){reject_admission(c);continue;}
        if (status) {
            pr_err("MODEL_REQUEST_ERROR stage=text instance=%llu status=%d\n",c->instance,status);
            /* The encoder/adoption Op is fenced and no engine reservation
             * exists yet. Return the error instead of resetting the stream. */
            for(unsigned j=0;j<c->count;j++)mos_owner_text_drop_for(c->text,c->ids[j]);
            c->count=0;c->read_eof=true;
            char error[256];
            scnprintf(error,sizeof(error),"{\"error\":\"request text preparation failed\",\"stage\":\"text\",\"status\":%d,\"instance\":%llu}",status,c->instance);
            control_response(index,400,error);
        }
    }
}
/* This check owns no text/model buffers beyond the existing connection.
 * Keeping phasePARSE preserves its original arrival and HTTP body untilReady. */
static int routed_request_ready(struct owner_connection *c) {
    if(!c->instance)return 1;
    /* The initial park may already be fenced while its operation receipt
     * is still pending. Leave that transition to its sole owner before a
     * Request can post a wake or admit against the freshly adopted model. */
    if(mos_copy_activation_owns(c->instance))return 0;
    if(c->instance!=mos_instance_default() && copy_control_failed)return -5;
    if(c->instance==mos_instance_default() &&
       (control_failed || unload_requested || model_loading || (drain_requested&&!c->wake_requested)))return -16;
    struct mos_instance_info info;u64 after=0;
    while(mos_instance_next(after,&info)>0) {
        after=info.id;if(info.id!=c->instance)continue;
        bool started=false;int rc=mos_copy_request_ready(&info,&started);
        if(rc==1)mos_idle_wake_ready(c->instance,ktime_get_ns());
        if(started) {
            c->wake_requested=true;
            mos_idle_wake_started(c->instance,ktime_get_ns());
            if(c->instance==mos_instance_default())model_placing=true;
        }
        return rc;
    }
    return -116;
}
static int parse_body(unsigned index) {
    struct owner_connection *c = &clients[index];
    int ready=routed_request_ready(c);
    if(ready<0) {
        c->read_eof=true;
        char error[192];
        scnprintf(error,sizeof(error),"{\"error\":\"routed model activation failed\",\"instance\":%llu,\"status\":%d}",(unsigned long long)c->instance,ready);
        control_response(index,503,error);return 0;
    }
    if(!ready)return 0;
    if (text_connection >= 0)
        return 0;
    struct mos_text_model *flash=flash_instance&&flash_state()==1&&!flash_unload&&!flash_park_requested?mos_instance_text(flash_instance):NULL;
    int status = c->instance?mos_owner_text_post_open_named(mos_instance_model_name(c->instance),flash,c->body,c->length,c->wire,sizeof(c->wire)):
        mos_owner_text_post_open_routed(flash,c->body,c->length,c->wire,sizeof(c->wire));
    if (status == -EBUSY)
        return 0;
    if (status)
        return status;
    text_connection = index;
    text_started = component_timers ? ktime_get_ns() : 0;
    if (!profile_request_ns)
        profile_request_ns = text_started;
    text_started_busy = any_flight();
    c->phase = TOKENIZE;
    return 0;
}
static int admit(unsigned index) {
    struct owner_connection *c = &clients[index];
    if ((c->instance==mos_instance_default()&&drain_requested)||(c->instance==flash_instance&&(flash_unload||flash_park_requested||flash_placing))) {refuse(index);return 1;}
    unsigned free_count=0;
    for (unsigned i=0;i<OWNER_REQUESTS && free_count<c->count;i++)
        if (!requests[i].active) c->slots[free_count++]=i+1;
    if (free_count<c->count) return 0;
    unsigned at = 4;
    for (unsigned j = 0; j < c->count; j++) {
        u32 *w = c->wire + at;
        submissions[j] = (struct mos_submission){
            .id = w[0], .count = w[1], .budget = w[2], .prompt = w + 3};
        at += 3 + w[1];
    }
    int status =
        mos_admit_batch_for(c->instance,c->session, c->count, submissions, ktime_get_ns(), c->handles);
    if (status == -EMSGSIZE)
        return reject_admission(c);
    if (status == -ENOSPC || status == -EBUSY)
        return 0;
    if (status)
        return status;
    admitted_total += c->count;
    for (unsigned j = 0; j < c->count; j++) tokens_in += submissions[j].count;
    c->live = c->count;
    c->admitted = true;
    c->phase = STREAM;
    for (unsigned j = 0; j < c->count; j++) {
        struct owner_request *r = &requests[c->slots[j] - 1];
        memset(r, 0, offsetof(struct owner_request, events));
        r->active = true;
        r->connection = index;
        r->session = c->session;
        r->instance=c->instance;r->text=c->text;r->text_id=c->ids[j];
        r->handle = c->handles[j];
    }
    static const char headers[] =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: "
        "chunked\r\nConnection: keep-alive\r\n\r\n";
    memcpy(c->tx, headers, sizeof(headers) - 1);
    c->tx_have = sizeof(headers) - 1;
    return 1;
}
static void raw_push(struct owner_request *r, u32 op, u32 value) {
    if (r->tail - r->head == RAW_EVENTS)
        panic("owner output bound");
    r->events[r->tail++ % RAW_EVENTS] = (struct raw_event){op, value};
}
static int poll_instance(u64 instance) {
    u64 now = ktime_get_ns();
    if (last_poll_ns) {
        max_poll_gap_ns = max(max_poll_gap_ns, now - last_poll_ns);
        if (component_timers && mos_in_flight_for(instance))
            max_busy_poll_ns = max(max_busy_poll_ns, now - last_poll_ns);
    }
    last_poll_ns = now;
    bool was_flight = mos_in_flight_for(instance);
    int n = mos_poll_for(instance,completed);
    if (n < 0)
        return n;
    if (was_flight && !mos_in_flight_for(instance)) {
        finished_ns = ktime_get_ns();
        static const u64 bounds[] = {100000,500000,1000000,5000000,10000000,50000000,100000000};
        unsigned bucket = 0;
        u64 elapsed = now - step_started;
        while (bucket < ARRAY_SIZE(bounds) && elapsed > bounds[bucket]) bucket++;
        step_histogram[bucket]++;
        /* The absent-device fixture exercises changing worker roles and
         * object moves. Real model Steps contain only their own posted Ops. */
        if (!role_has_gpu)
            role_step_boundary();
    }
    /* A failed fence observation proves the full Step was not complete when
     * this poll began. Together with the next post return this bounds the
     * hardware-completion-to-doorbell interval without a new GPU timestamp. */
    if (component_timers && was_flight && mos_in_flight_for(instance))
        last_pending_ns = now;
    for (int j = 0; j < n; j++) {
        struct mos_event *e = completed + j;
        if (!e->request || e->request > OWNER_REQUESTS)
            return -EINVAL;
        unsigned slot=request_slot(instance,e->session,e->request);
        if (!slot) return -ESTALE;
        struct owner_request *r = &requests[slot - 1];
        if (!r->active || r->session != e->session ||
            memcmp(&r->handle, &e->handle, sizeof(e->handle)))
            return -ESTALE;
        if (e->cancelled) {
            cancellations++;
            r->retire_ready = true;
            raw_push(r, 17, 1);
        } else {
            /* Copy raw output, then make the next Step eligible before detokenizing. */
            raw_push(r, 16, e->token);
            tokens_out++;
            if (component_timers)
                profile_tokens++;
            if (mos_ack_for(r->instance,r->session, r->handle, ktime_get_ns()))
                return -EIO;
            if (e->terminal) {
                r->retire_ready = true;
                raw_push(r, 17, 0);
            }
        }
        if (clients[r->connection].phase == LOST) {
            unsigned index = r->connection;
            release_request(slot);
            if (!clients[index].live)
                clear_client(&clients[index]);
        }
    }
    return n;
}
static int post_instance(u64 instance) {
    if (mos_in_flight_for(instance))
        return 0;
    struct mos_ready_work ready;
    if (mos_ready_work_for(instance,&ready)) return -EINVAL;
    /* Prompts that arrive together are read together (an Image that batches prompts asks for a short wait): hold a ready prompt
     * until its own window passes. An idle Instance resets only its timer. */
    int gathered=mos_instance_gather_ready(instance,&ready,ktime_get_ns());
    if (gathered<0) return gathered;
    if (!gathered || (!ready.prefill&&!ready.decode)) return 0;
    /* The Image/provider chooses a supported prompt span. A fixed128-token
     * slice repeats whole native model Steps and decode queue turns for a
     * long prompt; its actual row/shape capacity bounds this preference. */
    if (mos_step_budget_for(instance,~0U, OWNER_BATCH,
                        OWNER_BATCH))
        return -EINVAL;
    u64 start = component_timers ? ktime_get_ns() : 0;
    int status = mos_submit_for(instance);
    /* Older Images have whole-prefill frames only. An unsupported metadata
     * plan has accepted no GPU Op; retry one Request with its available frame.
     * An uncertain submitted Op stays in flight and must never be retried. */
    if (status == -EINVAL && !mos_in_flight_for(instance) && ready.decode) {
        if (mos_step_budget_for(instance,~0U, 1, OWNER_BATCH))
            return -EINVAL;
        status = mos_submit_for(instance);
    }
    if (status > 0) step_started = last_poll_ns;
    if (status > 0 && start) {
        u64 end = ktime_get_ns();
        max_post_ns = max(max_post_ns, end - start);
        if (finished_ns && last_pending_ns)
            max_completion_to_post_bound_ns =
                max(max_completion_to_post_bound_ns, end - last_pending_ns);
        last_pending_ns = start;
    }
    if (status > 0 && finished_ns) {
        max_finish_to_post_ns = max(max_finish_to_post_ns, ktime_get_ns() - finished_ns);
        finished_ns = 0;
    }
    if (status == 0)
        finished_ns = 0;
    return status;
}
static int poll_step(void) {
    struct mos_instance_info info;u64 after=0;int total=0;
    while (mos_instance_next(after,&info)>0) {
        after=info.id;
        if (!info.live && !mos_in_flight_for(info.id)) continue;
        int n=poll_instance(info.id);if(n<0){pr_err("MODEL_STEP_ERROR instance=%llu stage=owner_poll status=%d\n",info.id,n);return n;}total+=n;
    }
    return total;
}
/* An Instance may post while every other Step in flight runs on a different
 * device channel. A Step that may take the captured path (-1) shares the one
 * channel every path reaches, so it waits for all others and they for it. */
static bool channel_free(u64 instance) {
    int mine=mos_instance_channel(instance);
    struct mos_instance_info other;u64 after=0;
    while (mos_instance_next(after,&other)>0) {
        after=other.id;
        if (other.id==instance || mos_in_flight_for(other.id)<=0) continue;
        int theirs=mos_instance_channel(other.id);
        if (mine<0 || theirs<0 || mine==theirs) return false;
    }
    return true;
}
static int post_step(void) {
    /* One device Step per channel. Flash and a native Instance on the
     * producer's two idle channels post independently, so the GPU time-slices
     * one's Step while the other's waits on its per-layer flag. Rotate
     * Instances at their fences; no model overwrites another's device state. */
    struct mos_instance_info info;u64 after=step_cursor,first=0;int posted=0;
    for (;;) {
        int found=mos_instance_next(after,&info);
        if (found<0) return found;
        if (!found) {after=0;found=mos_instance_next(0,&info);if(found<=0)return found;}
        if (info.id==first) return posted;
        if (!first) first=info.id;
        after=info.id;
        if (info.state!=1&&info.state!=2) continue;
        if (!channel_free(info.id)) continue;
        int rc=post_instance(info.id);
        if(rc<0)pr_err("MODEL_STEP_ERROR instance=%llu stage=owner_post status=%d\n",info.id,rc);
        if (rc<0) return rc;
        if (rc>0) {step_cursor=info.id;posted+=rc;}
    }
}
static void restart_client(unsigned index) {
    struct owner_connection *c = &clients[index];
    unsigned pending = c->pipeline_have;
    bool eof = c->read_eof;
    if (eof && !pending) {
        mos_net_close(index);
        clear_client(c);
        return;
    }
    clear_client(c);
    c->used = true;
    c->read_eof = eof;
    c->served = true;
    c->have = pending;
    if (++next_session == 0)
        panic("owner session exhausted");
    c->session = next_session;
    c->deadline = ktime_get_ns() + 30ULL * NSEC_PER_SEC;
    if (pending) {
        c->header[pending] = 0;
        if (parse_header(index) < 0)
            lose_connection(index);
    }
}
static int send_one(void) {
    for (unsigned k = 0; k < connections; k++) {
        unsigned index = write_cursor++ % connections;
        struct owner_connection *c = &clients[index];
        if (!c->used || c->phase == LOST || c->tx_sent == c->tx_have)
            continue;
        int n = mos_net_write(index, c->tx + c->tx_sent, c->tx_have - c->tx_sent);
        if (n == -EAGAIN)
            continue;
        if (n <= 0) {
            lose_connection(index);
            return 1;
        }
        c->tx_sent += n;
        if (c->tx_sent < c->tx_have)
            return 1;
        if (c->tx_terminal) {
            release_request(c->tx_terminal);
            c->tx_terminal = 0;
        }
        c->tx_have = c->tx_sent = 0;
        if (c->tx_final)
            restart_client(index);
        return 1;
    }
    return 0;
}
static int event_one(void) {
    for (unsigned k = 0; k < OWNER_REQUESTS; k++) {
        unsigned id = event_cursor++ % OWNER_REQUESTS + 1;
        struct owner_request *r = &requests[id - 1];
        if (!r->active || r->head == r->tail)
            continue;
        struct owner_connection *c = &clients[r->connection];
        if (c->phase == LOST || c->tx_have)
            continue;
        struct raw_event *e = &r->events[r->head % RAW_EVENTS];
        bool busy = any_flight();
        u64 start = component_timers ? ktime_get_ns() : 0;
        int n = mos_owner_text_event_for(r->text,r->text_id, e->op, e->value, c->tx + 16, EVENT_BYTES);
        if (n < 0)
            return n;
        if (text_connection >= 0)
            encode_overlap_events++;
        u64 elapsed = start ? ktime_get_ns() - start : 0;
        if (start)
            max_event_ns = max(max_event_ns, elapsed);
        if (start && busy)
            max_busy_event_ns = max(max_busy_event_ns, elapsed);
        if (start && e->op == 16 && profile_request_ns && !profile_first_token_ns)
            profile_first_token_ns = ktime_get_ns();
        int prefix = scnprintf(c->tx, 16, "%x\r\n", n);
        memmove(c->tx + prefix, c->tx + 16, n);
        memcpy(c->tx + prefix + n, "\r\n", 2);
        c->tx_have = prefix + n + 2;
        c->tx_sent = 0;
        r->head++;
        if (e->op == 17)
            c->tx_terminal = id;
        return 1;
    }
    return 0;
}
/* A Step can produce one token and one terminal event for each batch row.
 * Drain that bounded batch without re-polling TCP between its SSE writes.
 * Backpressure or a larger existing backlog continues on the next owner pass.
 */
static bool drain_output(void) {
    bool progress = false;
    for (unsigned n = 0; n < 2 * OWNER_BATCH + 1; n++) {
        u64 begin = component_timers ? ktime_get_ns() : 0;
        int event = event_one();
        profile_since(EVENT, begin);
        if (event < 0)
            panic("owner detokenizer");
        if (component_timers)
            profile_events += event;
        begin = component_timers ? ktime_get_ns() : 0;
        int sent = send_one();
        profile_since(SEND, begin);
        if (!event && !sent)
            break;
        progress = true;
    }
    if (component_timers && progress)
        profile_output_batches++;
    return progress;
}
static int receive_one(void) {
    int progress = 0;
    for (unsigned k = 0; k < connections; k++) {
        unsigned index = receive_cursor++ % connections;
        struct owner_connection *c = &clients[index];
        if (!c->used || c->phase == LOST)
            continue;
        /* The helper owns these buffers. Even peer-close/timeout cannot recycle
         * them before its completion word is acquired. TCP still polls above. */
        if (c->phase == TOKENIZE || c->phase == ADOPT)
            continue;
        if ((c->phase==HEAD||c->phase==BODY) && ktime_get_ns() > c->deadline) {
            lose_connection(index);
            return 1;
        }
        if (c->phase == STREAM) {
            int status = -EAGAIN;
            if (!c->read_eof && c->pipeline_have < HEAD_BYTES) {
                status = mos_net_read(index, c->header + c->pipeline_have,
                                      min(HEAD_BYTES - c->pipeline_have, 4096U));
                if (status > 0) {
                    c->pipeline_have += status;
                    progress = 1;
                }
            }
            if (status == 0) {
                c->read_eof = true;
                progress = 1;
            } else if (status < 0 && status != -EAGAIN) {
                lose_connection(index);
                progress = 1;
            }
            if (c->used && c->ended == c->count && !c->tx_have) {
                static const char done[] = "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
                memcpy(c->tx, done, sizeof(done) - 1);
                c->tx_have = sizeof(done) - 1;
                c->tx_final = true;
                progress = 1;
            }
            continue;
        }
        if (c->phase == RESPONSE)
            continue;
        if (c->phase == PARSE) {
            if (parse_body(index))
                lose_connection(index);
            if (c->phase != PARSE)
                return 1;
            continue;
        }
        /* admit_boundary admits waiting Requests in arrival order. */
        if (c->phase == ADMIT)
            continue;
        void *target = c->phase == HEAD ? (void *)(c->header + c->have)
                                        : (void *)(c->body + c->body_have);
        unsigned bytes = c->phase == HEAD ? HEAD_BYTES - c->have : c->length - c->body_have;
        int got = mos_net_read(index, target, min(bytes, 4096U));
        if (got == -EAGAIN) {
            if(c->phase==HEAD&&!c->have&&c->served&&mos_net_reclaim_idle(index)>0) {
                idle_released++;
                clear_client(c);
                return 1;
            }
            continue;
        }
        if (got == 0 && c->phase == HEAD && !c->have) {
            mos_net_close(index);
            clear_client(c);
            return 1;
        }
        if (got <= 0) {
            lose_connection(index);
            return 1;
        }
        if (c->phase == HEAD) {
            c->have += got;
            c->header[c->have] = 0;
            if (parse_header(index) < 0)
                lose_connection(index);
        } else {
            c->body_have += got;
            if (c->body_have == c->length)
                c->phase = PARSE;
        }
        return 1;
    }
    return progress;
}
/* Requests beyond a full batch wait here. Each Instance admits its oldest
 * waiting Request first; when that one has no room, the Instance's later
 * Requests keep their place behind it, and other Instances still admit. */
static void admit_boundary(void) {
    u64 pass = ++admission_passes;
    for (unsigned budget = 4; budget;) {
        int oldest = -1;
        for (unsigned i = 0; i < connections; i++) {
            struct owner_connection *c = &clients[i];
            if (c->used && c->phase == ADMIT && c->held != pass &&
                (oldest < 0 || c->arrival < clients[oldest].arrival))
                oldest = i;
        }
        if (oldest < 0)
            return;
        int status = admit(oldest);
        if (status) {
            if (status < 0)
                lose_connection(oldest);
            budget--;
            continue;
        }
        for (unsigned i = 0; i < connections; i++)
            if (clients[i].used && clients[i].phase == ADMIT &&
                clients[i].instance == clients[oldest].instance)
                clients[i].held = pass;
    }
}
int modelos_serve_prepare(void) {
    int status = mos_init(0);
    if (!status && mos_engine_prefix_start)
        status = mos_engine_prefix_start();
    if (status)
        return status;
    status = mos_owner_text_init();
    if (!status) {
        pr_info("MODEL_OBJECTS ready=1 rust=1 owner_http=1\n");
        pr_info("SERVE_USER_ENTRY compiled_out=1 no_initramfs=1\n");
    }
    return status;
}
static void *owner_storage(const char *what, u64 bytes) {
    struct mos_object_id id;
    int status = mos_role_ram_alloc(4, bytes, 4096, &id);
    void *cpu = status ? NULL : mos_owner_ram_address(id, bytes);
    if (!cpu)
        panic("owner %s storage connections=%u bytes=%llu status=%d", what, connections,
              bytes, status);
    return cpu;
}
int modelos_serve_worker(unsigned int cpu) {

    if (cpu)
        return 0;
    struct mos_net_config cfg = {
        .ipv4 = {10, 0, 2, 15}, .gateway = {10, 0, 2, 2}, .prefix_len = 24, .port = 8000};
    int status = mos_nic_init(cfg.mac);
    if (status)
        panic("owner NIC init %d", status);
    get_random_bytes(&cfg.random_seed, sizeof(cfg.random_seed));
    /* Connections follow the default Image's batch capacity: one batch of
     * Requests runs while one more batch waits in HTTP, admitted in arrival
     * order. One more keeps the port open for controls when the Image admits
     * nothing. A small batch keeps at least 32, so a load client and its
     * control clients fit. Past that, TCP defers new SYNs until a
     * connection closes. */
    u32 batch = mos_admission_capacity();
    connections = max(2 * batch + 1, 32U);
    clients = owner_storage("HTTP", (u64)connections * sizeof(*clients));
    for (unsigned i = 0; i < connections; i++)
        clear_client(&clients[i]);
    cfg.slots = connections;
    u64 net_bytes = mos_net_storage_bytes(connections);
    status = mos_net_init(&cfg, owner_storage("TCP", net_bytes), net_bytes, ktime_get_ns());
    if (status)
        panic("owner TCP init %d connections=%u", status, connections);
    pr_info("OWNER_CONNECTIONS connections=%u batch=%u http_bytes=%llu tcp_bytes=%llu\n",
            connections, batch, (u64)connections * sizeof(*clients), net_bytes);
    pr_info("SERVE_READY port=8000 owner_http=1 polled_tcp=1 core_lock=0 loopback=0 cpl=0 "
            "mm=none "
            "text_helper=1\n");
    for (;;) {
        u64 loop_start = component_timers ? ktime_get_ns() : 0;
        int polled = poll_step();
        u64 stage_start = profile_since(CORE_POLL, loop_start);
        if (polled < 0)
            panic("owner Step poll failed status=%d; buffers quarantined",polled);
        poll_text();
        poll_control();
        profile_since(TEXT_POLL, stage_start);
        u64 network_start = component_timers ? ktime_get_ns() : 0;
        if (mos_net_poll(ktime_get_ns()))
            panic("owner network poll");

        if (network_start)
            max_net_poll_ns = max(max_net_poll_ns, ktime_get_ns() - network_start);
        if (component_timers && mos_net_full_snapshots() != full_seen) {
            full_seen = mos_net_full_snapshots();
            memset(full_http, 0, sizeof(full_http));
            for (unsigned i = 0; i < connections; i++) {
                struct owner_connection *c = &clients[i];
                if (c->used)
                    full_http[c->phase == HEAD && !c->have && c->served ? 0 : c->phase + 1]++;
            }
        }
        profile_since(NET_POLL, network_start);
        for (unsigned j = 0; j < 4; j++) {
            int index = mos_net_accept();
            if (index == -EAGAIN)
                break;
            if (index < 0)
                panic("owner accept %d", index);
            if (clients[index].used) {
                mos_net_abort(index);
                continue;
            }
            if (++next_session == 0)
                panic("owner session exhausted");
            clients[index].used = true;
            clients[index].session = next_session;
            clients[index].deadline = ktime_get_ns() + 30ULL * NSEC_PER_SEC;
        }
        stage_start = component_timers ? ktime_get_ns() : 0;
        bool received = false;
        for (unsigned n = 0; n < connections && receive_one(); n++)
            received = true;
        admit_boundary();
        profile_since(RECEIVE, stage_start);
        stage_start = component_timers ? ktime_get_ns() : 0;
        int posted=post_step();
        if (posted < 0)
            panic("owner Step post failed status=%d; buffers quarantined",posted);
        profile_since(CORE_POST, stage_start);
        bool wrote = drain_output();
        if (received || wrote || polled > 0) {
            stage_start = component_timers ? ktime_get_ns() : 0;
            if (mos_net_flush(ktime_get_ns()))
                panic("owner network flush");
            if (component_timers)
                profile_flushes++;
            profile_since(FLUSH, stage_start);
        }
        poll_idle_models(ktime_get_ns());
        bool quiet = !mos_copy_activation_pending() && !flash_loading && !flash_unload && !flash_park_requested && !flash_placing && !model_loading && !unload_requested && !park_requested && !model_placing && !any_flight() && !any_placement() && text_connection < 0;
        if (quiet) {
            struct mos_instance_info info;u64 after=0;
            while (mos_instance_next(after,&info)>0) {after=info.id;if(info.live){quiet=false;break;}}
        }
        for (unsigned i = 0; quiet && i < connections; i++)
            if (clients[i].used && (clients[i].phase != HEAD || clients[i].have))
                quiet = false;
        if (loop_start) {
            profile_since(ACTIVE_LOOP, loop_start);
            profile_loops++;
        }
        if (quiet) {
            u64 begin = component_timers ? ktime_get_ns() : 0;
            role_net_wait(mos_idle_wait_deadline(mos_net_next_poll_ns(ktime_get_ns())));
            profile_since(IDLE_WAIT, begin);
        } else
            cpu_relax();
    }
}
