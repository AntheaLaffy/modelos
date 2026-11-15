#!/usr/bin/env python3
"""Migrated owner capability checks; launched only by the unified GPU suite."""

import asyncio
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
def multi_image_smoke(job, cfg):
    """Functional private Instances, using the existing compiled client/corpus."""
    deadline = time.monotonic() + cfg.get("timeout_s", 180)
    while not (job / "start.json").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("missing canonical guest start receipt")
        time.sleep(.01)
    activation = json.loads((job / "start.json").read_text())
    base = activation["base"]
    def control(path, method="POST"):
        response = requests.request(method, base + path, timeout=30, data=b"")
        if not response.ok:
            # Keep the backend's exact terminal receipt before requests raises
            # an exception that otherwise retains only status and URL.
            with (job/'control-errors.jsonl').open('a') as log:
                log.write(json.dumps(dict(method=method,path=path,status=response.status_code,
                    body=response.text,observed_ns=time.monotonic_ns()))+'\n')
        response.raise_for_status()
        return response.json()
    def snapshot():
        return control("/modelos/control/stats", "GET")
    def state(instance, wanted):
        until = time.monotonic() + 30
        while True:
            current = snapshot()
            row = next((r for r in current['instance_profiles'] if r['instance'] == instance), None)
            if row is not None and row['state'] == wanted:
                return current
            if time.monotonic() >= until:
                raise RuntimeError(("Instance transition timed out", instance, wanted, current))
            time.sleep(.01)
    before = snapshot()
    native = next(r for r in before['instance_profiles'] if r['image'] == cfg['multi_image_smoke']['image'])
    default = native['instance']
    copies = [default]
    images=cfg['multi_image_smoke'].get('images') or [dict(
        image=cfg['multi_image_smoke']['image'],model=cfg['multi_image_smoke']['model'])
        for _ in range(cfg['multi_image_smoke']['copies'])]
    assert len(images)==cfg['multi_image_smoke']['copies'] and images[0]['image']==native['image']
    from eval.perf import _source_copies
    wanted={entry['model']:entry['device'] for entry in images[1:] if 'device' in entry}
    sources={model:source for source,model,_ in _source_copies(
        lambda method,path:control(path,method),wanted,job) } if wanted else {}
    checkpoint_types=len({entry['image'] for entry in images})
    result = dict(pass_=False, diagnostic=True, copies=copies, traffic=[], transitions=[],
                  boundary="Functional private native Instances in one guest; explicit Image/source selection, no density, independent quality or SLO claim",
                  before=before)
    def transition(instance, wake):
        path = "/modelos/control/" + ("load" if wake else "park") if instance == default else "/modelos/control/copies/%d/%s" % (instance, "wake" if wake else "park")
        begin = time.monotonic_ns()
        if wake:control(path)
        snap = state(instance, 1 if wake else 5)
        row=next(r for r in snap['instance_profiles'] if r['instance']==instance)
        assert row['storage_status']==0 and row['storage'] is not None
        physical=row['storage']
        if wake:assert physical['weights_vram_bytes']>0
        else:assert physical['weights_ram_bytes']>0 and physical['weights_vram_bytes']==0
        if not wake:
            assert all(physical[key]==0 for key in ('working_tensor_ram_bytes','working_tensor_vram_bytes','kv_ram_bytes','kv_vram_bytes','frames_ram_bytes','frames_vram_bytes'))
        result['transitions'].append(dict(instance=instance, operation="wake" if wake else "idle_park",
                                          elapsed_ns=time.monotonic_ns()-begin, snapshot=snap))
        (job / "multi-image-progress.json").write_text(json.dumps(result, indent=2)+"\n")
    result['activation_operations'] = []
    for entry in images[1:]:
        path="/modelos/control/copies/retain"
        if 'device' in entry:path+="/%d" % sources[entry['model']]
        posted = control(path)
        operation=dict(posted=posted)
        result['activation_operations'].append(operation)
        (job / "multi-image-progress.json").write_text(json.dumps(result,indent=2)+"\n")
        created = posted
        while created['state'] == 'loading':
            if time.monotonic() >= deadline:
                raise RuntimeError(("Copy activation timed out", created))
            created = control("/modelos/control/loads/%d" % posted['operation'], "GET")
            if created['state'] == 'loading':time.sleep(.001)
        assert created['state'] == 'retained' and created['target_state']=='retained' and created['status'] == 0
        assert created['operation'] == posted['operation'] and not created['retained_context']
        assert created['image']==entry['image'], (entry,created)
        operation['ready']=created
        copies.append(created['instance'])
        (job / "multi-image-progress.json").write_text(json.dumps(result, indent=2)+"\n")
    assert len(set(copies)) == len(copies) == cfg['multi_image_smoke']['copies']
    result['loaded'] = snapshot()
    loaded_rows=[next(r for r in result['loaded']['instance_profiles'] if r['instance']==instance) for instance in copies]
    assert all(r['storage_status']==0 for r in loaded_rows)
    assert [r['image'] for r in loaded_rows]==[entry['image'] for entry in images]
    result['image_bindings']=[dict(instance=instance,**entry) for instance,entry in zip(copies,images)]
    for row in loaded_rows:
        if row['instance']==default:
            assert row['state']==1 and row['storage']['weights_vram_bytes']>0
        else:
            assert row['state']==5 and row['storage']['weights_ram_bytes']>0 and row['storage']['weights_vram_bytes']==0
            assert all(row['storage'][key]==0 for key in ('working_tensor_vram_bytes','kv_vram_bytes','frames_vram_bytes'))
    assert len({r['storage']['owner'] for r in loaded_rows})==len(copies)
    result['initial_physical_storage']={str(r['instance']):r['storage'] for r in loaded_rows}
    cases = [json.loads(line) for line in Path(cfg['corpus']).read_text().splitlines() if line.strip()]
    result.update(distinct_instances=len(copies), checkpoint_types=checkpoint_types, requests=len(cases), complete=0)
    # Functional timer, not an SLO or measured wake budget. Stats polling
    # must not refresh observed Model activity or it would prevent this park.
    result['idle_policy_ns']=10000000
    for instance in copies:
        control("/modelos/control/idle/%d/%d" % (instance,result['idle_policy_ns']))
    for instance in copies:
        transition(instance, False)
    trace_start = time.monotonic_ns()
    for index, case in enumerate(cases):
        due = trace_start + case['arrival_ns']
        time.sleep(max(0, (due-time.monotonic_ns())/1e9))
        instance = copies[case['copy']]
        # The direct Request triggers retained activation. No control wake
        # runs before its measured HTTP first token on this functional pass.
        assert next(r for r in snapshot()['instance_profiles'] if r['instance']==instance)['state']==5
        wake_request_begin=time.monotonic_ns()
        replay = job / ("multi-image-%d.jsonl" % index)
        replay.write_text(json.dumps(dict(case, arrival_ns=0))+"\n")
        output = job / ("multi-image-%d-requests.json" % index)
        model=images[case['copy']]['model']
        settings = dict(engine="modelos", protocol="sglang", model=model,
                        url=base+"/generate/%d" % instance, replay=str(replay), replay_time_scale=1,
                        model_map={case['model_id']:dict(url=base+"/generate/%d" % instance, model=model)},
                        timeout_ms=15000, allow_missing_reference=True, capture_reference=True, diagnostic=True,
                        output=str(output), raw_output=str(job/("multi-image-%d-observed.jsonl" % index)),
                        qemu_pids=activation['qemu_pids'], launcher_manifest=activation['launcher'])
        config = job / ("multi-image-%d-config.json" % index)
        config.write_text(json.dumps(settings)+"\n")
        with (job / ("multi-image-%d-client.log" % index)).open('w') as log:
            subprocess.run([cfg['loadgen'], str(config)], stdout=log, stderr=subprocess.STDOUT, check=True)
        measured = json.loads(output.read_text())
        assert measured['requests'] == measured['complete'] == 1
        assert measured['complete_output_tokens'] == case['output_tokens']
        ready_snapshot=snapshot()
        # Automatic retirement may already have started after the last token;
        # a completed Request proves readiness preceded its execution.
        assert next(r for r in ready_snapshot['instance_profiles'] if r['instance']==instance)['state'] in (1,2,3,5,7)
        wake_row=next(r for r in ready_snapshot['instance_profiles'] if r['instance']==instance)
        assert wake_row['http_wake_posts']==sum(t['instance']==instance for t in result['traffic'])+1
        assert wake_row['http_wake_ready_ns']>=wake_row['http_wake_started_ns']>0
        result['transitions'].append(dict(instance=instance,operation="request_wake",
            owner_wake_to_ready_ns=wake_row['http_wake_ready_ns']-wake_row['http_wake_started_ns'],
            owner_wake_boundary="Accepted HTTP retained activation post return to first owner-observed registry Ready on the guest owner monotonic clock after device/MMU fences; excludes preceding TCP/body arrival and includes owner scheduling.",
            elapsed_ns=time.monotonic_ns()-wake_request_begin,snapshot=ready_snapshot,
            boundary="Functional Request dispatch triggers retained activation; elapsed includes client setup, wake queue and full Request, not wake-only latency. Client TTFT includes its own Request-triggered activation."))
        result['traffic'].append(dict(instance=instance, case=case['case_id'], measurements=measured))
        result['complete'] = len(result['traffic'])
        transition(instance, False)
    for instance in copies[1:]:
        control('/modelos/control/copies/%d/unload' % instance)
    control("/modelos/control/idle/%d/0" % default)
    transition(default, True)
    result['after'] = snapshot()
    remaining = {r['instance'] for r in result['after']['instance_profiles']}
    assert all(instance not in remaining for instance in copies[1:])
    assert next(r for r in result['loaded']['instance_profiles'] if r['instance']==default)['state']==1
    assert all(next(r for r in result['loaded']['instance_profiles'] if r['instance']==instance)['state']==5 for instance in copies[1:])
    result.update(pass_=True, requests=len(cases), complete=len(result['traffic']),
                  distinct_instances=len(copies), checkpoint_types=checkpoint_types)
    return result


job = Path(sys.argv[1])
cfg = json.loads((job / "config.json").read_text())


def save(path, row):
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(row, indent=2) + "\n")
    temp.replace(path)


def witness(job, cfg):
    """Function-only agreement witness: every declared case, no timing.

    This is the one protocol a lane uses to say "the change I landed still
    produces the right tokens" without running a measured scene. The coordinator
    asked for it on 11-14 for A, B, C and E to share: the full GPU suite runs
    timed standard shapes before any custom worker, so reusing a perf scene to
    answer a yes/no question would break the no-speed-test direction.

    A scene turns it on with a `witness` block, either for one model:

        "witness": {"model": "Qwen3-8B", "shapes": [[128, 128, 1]]}

    or for a list, when one boot Image carries several models and each has its
    own reference engine (the HEAD smoke test):

        "witness": {"segments": [
            {"model": "Flash", "reference_corpus": "...", "activate": {...}},
            {"model": "Qwen3-0.6B", "reference_corpus": "..."}]}

    Each normal HTTP/SSE request is checked against its reference token ids
    and final text. Persist client stages before each potentially blocking
    call, plus complete replies and common-prefix/agreement ratios. No timed
    benchmark, cache-flush loop or metrics endpoint participates.

    The ratios are the result, not a threshold on them. Two reference runs of
    one engine disagree by themselves -- cold Strata against itself pools to
    0.850 and vLLM against SGLang to 0.732 on Qwen3-8B, measured 11-14 -- so
    reporting `exact: false` for an engine that produced the right tokens is
    normal. `pass_` asks only that every case completed its declared length
    and that the agreement is reported; a reader compares the ratios.
    """
    block = cfg["witness"]
    # A scene that lists segments reports ratios only; one that does not keeps
    # the old exact-ids requirement it was written under.
    listed = bool(block.get("segments"))
    segments = block.get("segments") or [dict(block, reference_corpus=cfg.get("reference_corpus"))]
    # The reference rows come from the Oracle (job/oracle.json), not from the
    # corpus: the corpus names the workload, the oracle names the expected
    # tokens. Activation and the endpoint select the Instance; `model` labels
    # the reference being checked.
    model = segments[0].get("model") if len(segments) == 1 else "segments"
    result = dict(pass_=False, diagnostic=True, boundary="function-only agreement; no SLO",
                  cases=0, shapes=[], model=model, reference=cfg["text_reference"],
                  segments=[])
    def progress(stage, **fields):
        with (job / "client.jsonl").open("a") as log:
            log.write(json.dumps(dict(stage=stage, **fields)) + "\n")

    connection = None
    try:
        from http.client import HTTPConnection, HTTPSConnection, RemoteDisconnected
        from urllib.parse import urlsplit
        from eval.boundary import parse_stream
        from urllib.request import Request, build_opener, ProxyHandler
        opener = build_opener(ProxyHandler({}))
        from eval.gates import Oracle

        while not (job / "start.json").exists():
            time.sleep(0.1)
        start = json.loads((job / "start.json").read_text())
        base = start["base"]
        address = urlsplit(base)
        connection = (HTTPSConnection if address.scheme == "https" else HTTPConnection)(address.netloc, timeout=60)

        def control(path, method="POST"):
            progress("control_start", method=method, path=path)
            # Status polling keeps one TCP connection throughout activation.
            # Mutations start fresh, so an idle-closed socket cannot hide
            # whether a POST was accepted; POSTs are never replayed here.
            if method != "GET":
                connection.close()
            target = address.path.rstrip("/") + path
            try:
                connection.request(method, target, body=b"" if method == "POST" else None)
                reply = connection.getresponse()
            except (ConnectionResetError, BrokenPipeError, RemoteDisconnected):
                connection.close()
                if method != "GET":
                    raise
                connection.request(method, target)
                reply = connection.getresponse()
            body = reply.read()
            progress("control_reply", method=method, path=path, status=reply.status, bytes=len(body))
            if reply.status >= 400:
                raise RuntimeError(("Control failed", method, path, reply.status, body.decode(errors="replace")))
            return json.loads(body) if body else {}

        if block.get("cache_bytes"):
            launcher=json.loads(Path(start["launcher"]).read_text())
            devices=launcher.get("cache_devices",[])
            if len(devices)!=1:raise RuntimeError("Witness needs its declared cache volume")
            device=devices[0]
            result["cache"]=dict(device=device,admission=control("/modelos/control/cache/"+device["name"]))
            save(job/"progress.json",result)

        for segment in segments:
            # Which reference judges this segment. `job/oracle.json` is the
            # DEFAULT fixture copied from the build (job.py:986), and the guest
            # hands it here as text_reference whether or not it belongs to the
            # model being asked. A segment that names a reference_corpus binds
            # the expected tokens of ITS model and shape; the default oracle is
            # only right for the model it was captured from.
            reference = segment.get("reference_corpus") or cfg["text_reference"]
            result["reference"] = str(reference)
            gate = Oracle(reference, cfg["gate_library"])
            # Activation: a segment may name the Image to serve from. The body
            # route is not a model alias -- a request lands on whichever
            # Instance the URL names -- so a model that is not the carrier's
            # default must be activated first and then addressed by its numeric
            # Instance id.
            endpoint_override = None
            activation = None
            activate = segment.get("activate")
            if activate and "device" not in activate:
                # An Image already declared by the carrier has a named load
                # control. The existing /generate body route selects it after
                # its own published model state becomes ready.
                from urllib.parse import quote
                posted = control("/modelos/control/load/" + quote(activate["model"], safe=""))
                deadline = time.monotonic() + 300
                while True:
                    snapshot = control("/modelos/control/stats", "GET")
                    created = next((row for row in snapshot["models"]
                                    if row["id"] == activate["model"]), {})
                    if created.get("state") == "ready":
                        break
                    if created.get("state") == "failed" or time.monotonic() >= deadline:
                        raise RuntimeError(("Image activation failed or timed out", created))
                    time.sleep(0.001)
                activation = dict(posted=posted, ready=created, instance=created.get("instance"))
            elif activate:
                from eval.perf import _source_copies

                wanted = {activate["model"]: activate["device"]}
                # `_source_copies` calls `control(method, path)`; this witness's
                # helper takes `(path, method="POST")`. Without the adapter the
                # enumeration asks for the URL "GET" with method
                # "/modelos/control/native-images".
                adapt = lambda method, path: control(path, method)
                sources = {name: source for source, name, _ in
                           _source_copies(adapt, wanted, job)}
                posted = control("/modelos/control/copies/retain/%d" % sources[activate["model"]])
                deadline = time.monotonic() + 300
                created = posted
                while created.get("state") == "loading":
                    if time.monotonic() >= deadline:
                        raise RuntimeError(("Copy activation timed out", created))
                    created = control("/modelos/control/loads/%d" % posted["operation"], "GET")
                    if created.get("state") == "loading":
                        time.sleep(0.001)
                if created.get("state") != "retained" or created.get("status") != 0:
                    raise RuntimeError(("Copy activation failed", created))
                activation = dict(posted=posted, ready=created,
                                  instance=created["instance"], image=created.get("image"))
                # The harness builds `url + "/generate"` itself, so the Instance
                # is selected by rewriting that suffix, exactly as perf.py:316 does
                # for a routed closed scene. Setting `base` to the instance root
                # instead would produce `/generate/<id>/generate`.
                endpoint_override = "/generate/%d" % created["instance"]
            elif listed:
                # Resolve the carrier Instance by its actual model name. A
                # parked Flash text component can still own the body route.
                snapshot = control("/modelos/control/stats", "GET")
                carrier = next((row for row in snapshot["models"]
                                if row["id"] == segment["model"] and row.get("default_instance")), None)
                if carrier is None:
                    raise RuntimeError(("No carrier Instance for witness model", segment["model"], snapshot))
                activation = dict(instance=carrier["default_instance"], ready=carrier)
                endpoint_override = "/generate/%d" % activation["instance"]
            # A segment may name the policy and its knobs, exactly as a perf
            # scene does (`eval/perf.py:519`), so a fixed share table is a
            # second segment of the same scene rather than another scene that
            # could drift from this one. What ran is saved beside the ratios,
            # because the knobs are what a reader has to know to read them.
            if segment.get("policy") and activation and activation.get("instance") is not None:
                instance = activation["instance"]
                selection = control("/modelos/control/policy/%d/%s" % (instance, segment["policy"]))
                for name, value in (segment.get("policy_knobs") or {}).items():
                    selection = control("/modelos/control/policy/%d/knob/%s/%d"
                                        % (instance, name, int(value)))
                # Re-state after the knobs: the reply is the table as the
                # Instance holds it now, and that is what gets recorded.
                if segment.get("policy_knobs"):
                    selection = control("/modelos/control/policy/%d/%s" % (instance, segment["policy"]))
                segmented_policy = selection
            else:
                segmented_policy = None

            cases_by_shape = {}
            for row in gate.cases:
                if row.get("phase") == "warmup":
                    continue
                inputs, outputs = row["input_ids"], row["output_ids"]
                batch = len(inputs) if isinstance(inputs[0], list) else 1
                for i, (ids, tokens) in enumerate(zip(inputs if batch > 1 else [inputs],
                                                      outputs if batch > 1 else [outputs])):
                    cases_by_shape.setdefault((len(ids), len(tokens), batch), []).append(dict(
                        input_ids=ids, output_ids=tokens,
                        case_id=row.get("case_id"),
                        text=row["text"][i] if batch > 1 else row["text"],
                        **({"output_text": row["output_text"][i] if batch > 1 else row["output_text"]}
                           if "output_text" in row else {})))
            segmented = dict(model=segment.get("model"), reference=str(reference),
                             label=segment.get("label"),
                             cases=sum(len(v) for v in cases_by_shape.values()),
                             activation=activation, policy=segmented_policy, shapes=[])
            result["cases"] += segmented["cases"]
            result["segments"].append(segmented)
            for shape in map(tuple, segment.get("shapes") or sorted(cases_by_shape)):
                group = cases_by_shape.get(shape)
                if not group:
                    raise AssertionError(f"witness shape {shape} has no reference case")
                batch = shape[2]
                for begin in range(0, len(group), batch):
                    selected = group[begin : begin + batch]
                    endpoint = endpoint_override or "/generate"
                    progress("generation_start", path=endpoint, model=segment.get("model"),
                             shape=list(shape), start=begin)
                    # The body's `model` is how the CPU text owner picks the
                    # Image: os/platform/text.c:67 classifies it, and
                    # os/server/text/src/lib.rs:548 maps a name to native (1)
                    # or Flash (2). Without it every segment lands on the
                    # carrier's default and the other model's ids are scored
                    # against the wrong engine's answers.
                    payload = dict(text=[case["text"] for case in selected], stream=True,
                                   sampling_params=dict(temperature=0, max_new_tokens=shape[1],
                                                        ignore_eos=True))
                    served = segment.get("served_model") or segment.get("model")
                    if served:
                        payload["model"] = served
                    request = Request(base + endpoint, data=json.dumps(payload).encode(),
                                      headers={"Content-Type": "application/json"}, method="POST")
                    with opener.open(request, timeout=cfg.get("timeout_s", 180)) as reply:
                        progress("generation_headers", status=reply.status)
                        lines = []
                        with (job / "witness.sse").open("ab") as transcript:
                            for raw in reply:
                                lines.append(raw.rstrip(b"\r\n"))
                                transcript.write(raw)
                                transcript.flush()
                    outputs, texts, counts, _ = parse_stream(lines, batch, shape[1], "sglang")
                    protocol_completed = (any(line.strip() == b"data: [DONE]" for line in lines)
                                          and counts == [shape[1]] * batch)
                    streams = []
                    for case, tokens, text, count in zip(selected, outputs, texts, counts):
                        expected = case["output_ids"]
                        prefix = next((i for i, (x, y) in enumerate(zip(tokens, expected)) if x != y),
                                      min(len(tokens), len(expected)))
                        matched = sum(x == y for x, y in zip(tokens, expected))
                        # A reference that records ids but no text (a Strata
                        # capture of tokens) cannot disagree about text; saying
                        # `exact` is false for a byte-identical stream made
                        # three correct answers read as failures.
                        reference_text = case.get("output_text")
                        exact = bool(len(tokens) == shape[1] and count == shape[1]
                                     and tokens == expected
                                     and (reference_text is None or text == reference_text))
                        streams.append(dict(case_id=case.get("case_id"),
                                            output_ids=tokens, output_text=text,
                                            reference_ids=expected, reference_text=reference_text,
                                            completion_tokens=count,
                                            common_prefix=f"{prefix}/{len(expected)}",
                                            common_prefix_fraction=prefix / len(expected) if expected else None,
                                            agreement=f"{matched}/{len(expected)}",
                                            agreement_rate=matched / len(expected) if expected else None,
                                            exact=exact))
                    exact_streams = sum(row["exact"] for row in streams)
                    # What the gate demands. A scene that lists `segments` is
                    # the HEAD smoke test: it compares against engines whose
                    # own reruns disagree, so it reports the ratios and asks
                    # only that every case completed its declared length. A
                    # scene without `segments` predates that -- it names one
                    # model and one reference and has always required exact
                    # ids -- so it keeps requiring them.
                    passed = protocol_completed if listed else \
                        (exact_streams == batch and protocol_completed)
                    progress("generation_complete", shape=list(shape), start=begin,
                             exact_streams=exact_streams, expected_streams=batch,
                             protocol_completed=protocol_completed)
                    segmented["shapes"].append(dict(shape=list(shape), start=begin,
                        exact_streams=exact_streams, expected_streams=batch, streams=streams,
                        protocol_completed=protocol_completed, pass_=passed))
                    result["shapes"].append(segmented["shapes"][-1])
                    if not passed:
                        raise AssertionError(
                            f"witness {segment.get('model')} {shape} start {begin}: "
                            f"{exact_streams}/{batch} exact, counts={counts}, "
                            f"protocol_completed={protocol_completed}, "
                            f"exact_required={not listed}")
            if listed:
                # Retire each model's live GPU state before the next model
                # activates. The controls differ for the named Flash Image,
                # the carrier and retained native copies; identity comes from
                # the activation receipt, never an assumed instance number.
                instance = activation["instance"]
                if activate and "device" not in activate:
                    from urllib.parse import quote
                    path = "/modelos/control/park/" + quote(activate["model"], safe="")
                elif activate:
                    path = "/modelos/control/copies/%d/park" % instance
                else:
                    path = "/modelos/control/park"
                posted = control(path)
                deadline = time.monotonic() + 300
                while True:
                    snapshot = control("/modelos/control/stats", "GET")
                    parked = next((row for row in snapshot["instance_profiles"]
                                   if row["instance"] == instance), None)
                    if parked is not None and parked["state"] == 5:
                        break
                    if (parked is not None and parked["state"] == 4) or time.monotonic() >= deadline:
                        raise RuntimeError(("Witness park failed or timed out", instance, snapshot))
                    time.sleep(0.001)
                segmented["park"] = dict(posted=posted, ready=parked)
                save(job / "progress.json", result)
        result["pass_"] = True
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    finally:
        if connection is not None:
            connection.close()
    save(job / "done.json", result)
    return result

if cfg.get("witness"):
    result = witness(job, cfg)
    raise SystemExit(0 if result['pass_'] else 1)

if cfg.get("multi_image_smoke"):
    try:
        result = multi_image_smoke(job, cfg)
    except BaseException as error:
        progress = job / "multi-image-progress.json"
        result = json.loads(progress.read_text()) if progress.exists() else {}
        result.update(pass_=False, diagnostic=True, error=repr(error), traceback=traceback.format_exc())
    save(job / "done.json", result)
    raise SystemExit(0 if result['pass_'] else 1)


result = dict(
    pass_=False,
    diagnostic=True,
    rows=[],
    gate_tokens=0,
    idle=[],
    closed_only=cfg.get("closed_only", False),
)
try:
    os.sched_setaffinity(0, {20, 21, 22, 23})
    from sglang.benchmark import one_batch_server as harness

    harness.DEFAULT_TIMEOUT = 30
    import torch

    assert (torch.ones(2, 2) @ torch.ones(2, 2)).tolist() == [[2.0, 2.0], [2.0, 2.0]]
    from eval.boundary import measure
    from eval.gates import Oracle, require_owner_trace

    gate = Oracle(cfg["text_reference"], cfg["gate_library"])
    save(job / "ready.json", dict(torch=torch.__version__))
    while not (job / "start.json").exists():
        time.sleep(0.1)
    activation = json.loads((job / "start.json").read_text())
    base = activation["base"]
    references = gate.cases
    cases = {}
    for row in references:
        if row.get("phase") == "warmup":
            continue
        inputs = row["input_ids"]
        outputs = row["output_ids"]
        batch = len(inputs) if isinstance(inputs[0], list) else 1
        for i, (ids, tokens) in enumerate(
            zip(inputs if batch > 1 else [inputs], outputs if batch > 1 else [outputs])
        ):
            item = dict(
                input_ids=ids, output_ids=tokens, text=row["text"][i] if batch > 1 else row["text"]
            )
            if "output_text" in row:
                item["output_text"] = row["output_text"][i] if batch > 1 else row["output_text"]
            cases.setdefault((len(ids), len(tokens), batch), []).append(item)

    def stats():
        return requests.get(base + "/modelos_stats", timeout=10).json()

    def drain():
        deadline = time.monotonic() + 10
        while True:
            current = stats()
            if current["live"] == 0:
                return current
            assert time.monotonic() < deadline, "Requests did not drain"
            time.sleep(0.01)

    for shape in map(
        tuple,
        cfg.get("closed_shapes")
        or [(128, 128, 1), (128, 128, 16), (128, 128, 64), (64, 1, 1), (512, 1, 1)],
    ):
        input_len, output_len, batch = shape
        result["stage"] = f"{input_len}/{output_len} B{batch}"
        save(job / "progress.json", result)
        group = cases[shape]
        assert len(group) >= batch and len(group) % batch == 0
        for start in range(0, len(group), batch):
            selected = group[start : start + batch]
            row, outputs = measure(
                base,
                selected,
                input_len,
                output_len,
                job / "gate.jsonl",
                "M1-worker-gate",
                strict_gate=False,
            )
            # Preserve all responses before the same exact gate fails, rather than
            # losing the other rows when the first mismatch raises inside the client.
            with (job / "worker-gate-vectors.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            shape=shape,
                            start=start,
                            outputs=outputs,
                            expected=[c["output_ids"] for c in selected],
                            output_texts=row["output_texts"],
                            expected_texts=[c.get("output_text") for c in selected],
                        )
                    )
                    + "\n"
                )
            result.setdefault("mismatches", []).append(dict(shape=shape,start=start,
                exact_streams=row["exact_streams"],expected_streams=row["expected_streams"],
                mismatch_rate=1-row["exact_streams"]/batch))
            result["gate_tokens"] += batch * output_len
        for repeat in range(3):
            row, _ = measure(
                base, group[:batch], input_len, output_len, job / "timed.jsonl", "M1-text"
            )
            result["rows"].append(
                dict(
                    input_len=input_len,
                    output_len=output_len,
                    batch=batch,
                    repeat=repeat,
                    output_tokens_per_second=batch * output_len / row["latency"],
                    latency_s=row["latency"],
                    gate_tokens=batch * output_len,
                )
            )
        save(job / "progress.json", result)
    if cfg.get("prefix_tokens"):
        # A real text request populates the precharged immutable KV bank. Repeated
        # requests must skip exactly that prefix while retaining the complete
        # independent worker vectors. Exact shared prefixes hit across distinct
        # suffixes; different prefixes and explicit flushes must miss.
        prefix_tokens = cfg["prefix_tokens"]
        long_length = 512 if prefix_tokens == 128 else 1088
        result["prefix"] = []
        result["prefix_tokens"] = prefix_tokens
        long_cases = cases[(long_length, 128, 1)]
        assert len(long_cases) >= 2
        same_prefix = (
            long_cases[0]["input_ids"][:prefix_tokens] == long_cases[1]["input_ids"][:prefix_tokens]
        )
        assert same_prefix == (prefix_tokens == 1024)
        assert long_cases[0]["input_ids"] != long_cases[1]["input_ids"]
        sequence = [("miss-A", long_cases[0], True, False), ("hit-A", long_cases[0], False, True)]
        sequence += (
            [
                ("shared-B", long_cases[1], False, True),
                ("flush-B", long_cases[1], True, False),
                ("shared-A", long_cases[0], False, True),
            ]
            if same_prefix
            else [
                ("miss-B", long_cases[1], False, False),
                ("hit-B", long_cases[1], False, True),
                ("flush-B", long_cases[1], True, False),
            ]
        )
        for label, case, flush, hit in sequence:
            before = drain()
            if flush:
                requests.post(base + "/flush_cache", timeout=30).raise_for_status()
            row, _ = measure(
                base,
                [case],
                long_length,
                128,
                job / "prefix.jsonl",
                "M1-prefix-" + label,
                cache_policy="preflushed",
            )
            after = drain()
            hits = after["prefix_hits"] - before["prefix_hits"]
            publishes = after["prefix_publishes"] - before["prefix_publishes"]
            assert hits == int(hit) and publishes == int(not hit), (label, before, after)
            assert after["prefix_skipped_tokens"] - before[
                "prefix_skipped_tokens"
            ] == prefix_tokens * int(hit)
            result["gate_tokens"] += 128
            result["prefix"].append(
                dict(
                    case=label,
                    hits=hits,
                    publishes=publishes,
                    ttft_ms=row["last_ttft"] * 1000,
                    latency_s=row["latency"],
                    exact_tokens=128,
                )
            )
        # Disconnect a cache reader, invalidate lookup, then require an unrelated
        # source stream to survive and release every arena after its GPU fence.
        case = long_cases[1]
        got = []
        with requests.post(
            base + "/generate",
            json=dict(
                text=case["text"],
                stream=True,
                sampling_params=dict(
                    temperature=0, max_new_tokens=128, ignore_eos=True, stream_interval=1
                ),
            ),
            stream=True,
            timeout=(5, 30),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                got = json.loads(line[5:])["output_ids"]
                if len(got) >= 4:
                    break
        assert 4 <= len(got) < 128 and got == case["output_ids"][: len(got)], (
            "Cancelled cached reader differs from worker"
        )
        drain()
        requests.post(base + "/flush_cache", timeout=30).raise_for_status()
        measure(
            base,
            [long_cases[0]],
            long_length,
            128,
            job / "prefix.jsonl",
            "M1-prefix-survivor",
            cache_policy="preflushed",
        )
        result["gate_tokens"] += 128
        result["prefix_cancelled_tokens"] = len(got)
    if not cfg.get("closed_only"):
        # Functional cancellation uses the pre-existing cross-bucket worker fixtures,
        # separate from every timed/Poisson corpus; no measured responses are filtered.
        vectors = cases[(128, 128, 1)]
        assert len(vectors) >= 2, "Cancellation requires two own-worker vectors"
        import aiohttp

        async def cancel_pair():
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:

                async def request(cancel):
                    case = vectors[0 if cancel else 1 % len(vectors)]
                    got = []
                    terminal = None
                    async with session.post(
                        base + "/generate",
                        json=dict(
                            text=case["text"],
                            stream=True,
                            sampling_params=dict(
                                temperature=0,
                                max_new_tokens=128,
                                ignore_eos=True,
                                stream_interval=1,
                            ),
                        ),
                    ) as response:
                        response.raise_for_status()
                        async for line in response.content:
                            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                                continue
                            data = json.loads(line[5:])
                            got = data["output_ids"]
                            terminal = data["meta_info"].get("finish_reason")
                            if cancel and len(got) >= 4:
                                response.close()
                                return len(got)
                    assert terminal is not None, ("short survivor stream", len(got))
                    gate.check(case["output_ids"], case["output_text"], got, data["text"])
                    return len(got)

                return await asyncio.gather(request(True), request(False))

        result["cancellation"] = asyncio.run(cancel_pair())
        for sample in range(cfg.get("idle_samples", 5)):
            requests.post(base + "/flush_cache", timeout=30).raise_for_status()
            time.sleep(5)
            row, _ = measure(
                base,
                cases[(128, 128, 1)][:1],
                128,
                128,
                job / "idle.jsonl",
                "M1-idle",
                cache_policy="preflushed",
            )
            result["idle"].append(
                dict(idle_s=5, ttft_ms=row["last_ttft"] * 1000, token_gate="128/128")
            )
        load = json.loads(Path(cfg["open_config"]).read_text())
        load.update(
            owner_component_timers=True,
            url=base + "/generate",
            qemu_pids=activation["qemu_pids"],
            launcher_manifest=activation["launcher"],
            output=str(job / "open.json"),
            raw_output=str(job / "open.jsonl"),
        )
        save(job / "open-config.json", load)
        requests.post(base + "/flush_cache", timeout=30).raise_for_status()
        requests.post(base + "/modelos_profile/reset", timeout=30).raise_for_status()
        subprocess.run([cfg["loadgen"], str(job / "open-config.json")], check=True)
        result["open"] = json.loads((job / "open.json").read_text())
        result["open_policy"] = require_owner_trace(result["open"])
    deadline = time.monotonic() + 10
    while True:
        result["stats"] = stats()
        if result["stats"]["live"] == 0:
            break
        assert time.monotonic() < deadline, "Requests did not drain"
        time.sleep(0.01)
    assert result["stats"]["admitted"] == result["stats"]["released"]
    if not cfg.get("closed_only"):
        assert result["stats"]["cancellations"] > 0, "HTTP disconnect did not cancel a Request"
    result["pass_"] = True
except BaseException as error:
    result.update(error=repr(error), traceback=traceback.format_exc())
finally:
    save(job / "done.json", result)
raise SystemExit(0 if result["pass_"] else 1)
