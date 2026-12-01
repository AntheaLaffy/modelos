"""Plan-shaped benchmark adapter; all guests use guest.py and the job runner."""

import json
from contextlib import closing, contextmanager
import os
import operator
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
from eval.guest import launch, client_affinity, vendor, STOP, requested_role_memory
from eval.result import save
from eval.artifacts import verify
from eval.process import stop_group, own_descendants, client_group


def served_model(base, cfg):
    """Use the canonical owner's readiness contract, not an unsupported API."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if cfg["engine"] in ("modelos", "modelos-control"):
        model = cfg.get("served_model")
        if not isinstance(model, str) or not model:
            raise ValueError("ModelOS perf requires pinned served_model in the manifest")
        with opener.open(base + "/server_info", timeout=2) as reply:
            data = json.load(reply)
        if not isinstance(data.get("internal_states"), list):
            raise ValueError("Malformed ModelOS readiness response")
        return model
    query=urllib.request.Request(base + "/v1/models", headers=cfg.get("headers", {}))
    with opener.open(query, timeout=2) as reply:
        model = json.load(reply)["data"][0]["id"]
    if not isinstance(model, str) or not model:
        raise ValueError("Missing baseline model identity")
    return model


def execute(job, inputs):
    """Take the GPU lock outside the disposable benchmark child, as for gates."""
    config = inputs.get("perf") or inputs["lifecycle"]
    verify(config)
    if config.get("cold_start"):
        from eval.cold import execute as cold_start
        return cold_start(job, inputs)
    if config["engine"] != "modelos" and not config.get("payload"):
        import shutil
        from eval.stock import prepare, payload

        if config.get("lifecycle"):
            import shlex
            worker=Path(__file__).with_name("lifecycle.py")
            argv=[str(paths["venvs"] / "perf-vllm/bin/python"),str(worker),str(job)]
            (job/"guest.sh").write_text("set -eu\nexec "+shlex.join(argv)+"\n")
        else:
            script = Path(config["server_script"])
            declared = {item["path"] for item in config["artifacts"]}
            if str(script) not in declared:
                raise ValueError("Missing or changed accepted baseline server_script path")
            # llama.cpp reads its GGUF from the read-only models share; the
            # existing kernel/initrd guest needs no unrelated raw model disk.
            if not config.get("disk") and config["engine"] != "llamacpp":
                raise ValueError("Specify the accepted baseline local raw disk")
            shutil.copyfile(script, job / "guest.sh")
        mode=config.get("lifecycle",{})
        configured_mount=mode.get("disk_mount")
        mount=(Path(configured_mount) if isinstance(configured_mount,str) else job/"lifecycle/model") if configured_mount else None
        if mount:mount.mkdir(parents=True,exist_ok=True)
        data_mounts=config.get("data_disks",[])
        for disk in data_mounts:Path(disk["mount"]).mkdir(parents=True,exist_ok=True)
        read_roots=config.get("read_roots",[])
        if read_roots:
            # Include declared auxiliary inputs (stdio, scripts, corpora), not
            # just large model/runtime roots. Preserve the same guest paths.
            read_roots=[*read_roots,*(item["path"] for item in config.get("artifacts",[]))]
        prepare(job,disk_mount=mount,data_mounts=data_mounts,
            read_roots=read_roots,external_roots=[model['path'] for model in mode.get('models',[])],
            switch_root=any(model.get("checkpoint") for model in mode.get("models",[])))
        save(job / "perf-prepared.json", dict(payload=payload(job,kernel_args=config.get("kernel_args",())),
            local_read_inputs=json.loads((job/"local-read-inputs.json").read_text())["roots"]))
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(job),
    ]
    # A CPU-only guest never touches the GPU, so it does not hold the GPU lock: it runs beside the GPU
    # job on its own cgroup (eval/memory.py job_cgroup) instead of waiting for it. Every profile
    # that passes the device through takes the lock.
    if config.get("profile") != "cpu-only":
        command = ["flock", "--no-fork", str(paths["gpu_lock"]), *command]
    with subprocess.Popen(command) as child:
        try:
            code = child.wait()
        except BaseException:
            child.terminate()
            child.wait(timeout=10)
            raise
    result = json.loads((job / "perf-done.json").read_text())
    if code or not result["pass_"]:
        raise RuntimeError(result.get("error", "performance adapter failed"))
    return result



def model_state(control,target,state,timeout,poll_seconds=.001):
    """Return the owner snapshot and the final host completion bracket."""
    deadline=time.monotonic()+timeout
    previous_incomplete=None
    while True:
        query_begin=time.monotonic_ns()
        stats=control('GET','/modelos/control/stats')
        # A row appears when the boot registers that Image, which can be
        # after the readiness line: an absent row is a state to wait out,
        # not a missing model. Polling is the same wait the state loop does.
        row=next((row for row in stats['models'] if row['id']==target),None)
        if row is None:
            if time.monotonic()>=deadline:
                raise RuntimeError('Model never registered: '+target)
            previous_incomplete=query_begin
            time.sleep(poll_seconds)
            continue
        if row['state']==state:
            seen=time.monotonic_ns()
            return stats,dict(last_incomplete_query_start_ns=previous_incomplete,
                complete_response_ns=seen,
                interval_ns=seen-previous_incomplete if previous_incomplete is not None else None)
        if row['state']=='failed' or time.monotonic()>=deadline:
            raise RuntimeError('Model transition did not complete: '+target+' '+row['state'])
        previous_incomplete=query_begin
        time.sleep(poll_seconds)


def parked_cost(control, requests, target, samples, job, timeout, corpus):
    """Observe real parked object tiers and verify wake by completed Requests.

    `corpus` is the bounded traffic a wake must complete. Without one the helper replays the scene's whole
    replay (178 hour-trace requests in the many-model scene) once per sample, so the pass condition in
    `perf` -- which compares each sample's traffic against `len(cases)` -- never described what the parked
    Instance actually served. A parking scene therefore names its own small corpus."""
    from urllib.parse import quote
    from eval.counters import decode
    def counters():return decode(control('GET','/modelos_stats'))['engine']
    def difference(before,after,prefix):
        return {key:after[key]-before[key] if after[key] is not None and before[key] is not None else None
                for key in after if key.startswith(prefix)}
    poll_seconds=.001
    observation={}
    result=dict(diagnostic=True,samples=[],cases=len([line for line in Path(corpus).read_text().splitlines() if line.strip()]),control_poll_interval_ns=int(poll_seconds*1e9),
        boundary='One target Instance across park/wake cycles. Object-tier deltas use the final unloaded state; global shared reservations are retained. This does not establish a many-instance capacity maximum.')
    def wait(state):
        stats,event=model_state(control,target,state,timeout,poll_seconds)
        observation.clear();observation.update(event)
        return stats
    try:
        for index in range(samples):
            active=wait('ready');model=next(row for row in active['models'] if row['id']==target)
            suffix='/'+quote(target) if model.get('instance') else ''
            initial_profile=counters()
            begin=time.monotonic_ns();control('POST','/modelos/control/park'+suffix)
            parked=wait('retained')
            row=dict(sample=index,active=active,parked=parked,
                park_to_retained_ns=time.monotonic_ns()-begin,
                park_completion_observation=dict(observation),
                observed_parked_instances=sum(model['state']=='retained' for model in parked['models']))
            parked_profile=counters();row['park_profile']=difference(initial_profile,parked_profile,'park')
            result['samples'].append(row);save(job/'parking.json',result)
            begin=time.monotonic_ns();control('POST','/modelos/control/load'+suffix)
            row['restored']=wait('ready');row['wake_to_ready_ns']=time.monotonic_ns()-begin
            row['wake_completion_observation']=dict(observation)
            row['wake_profile']=difference(parked_profile,counters(),'wake')
            row['phase_boundary']='Guest-clock lifecycle Op wall intervals; submit includes CPU work, map includes MMU fence waits, copy ends at observed data semaphore, fence waits for completion of the final mapping, ready is bookkeeping. Host timing includes control HTTP and1ms poll sleeps; completion_observation.interval_ns bounds the final incomplete-query to ready-response interval, including HTTP/scheduling.'
            row['traffic']=requests('parking-'+str(index)+'-wake',corpus)
            save(job/'parking.json',result)
        control('POST','/modelos/control/unload'+suffix)
        result['unloaded']=wait('unloaded')
        for row in result['samples']:
            row['parked_delta_bytes']={tier:[value-base for value,base in zip(values,result['unloaded']['bytes'][tier])]
                for tier,values in row['parked']['bytes'].items()}
        return result
    finally:
        save(job/'parking.json',result)


def activation_cost(control,requests,target,resident_corpus,samples,storage,job,timeout,activation_corpus=None):
    """Activate one Instance, after another Model has served over HTTP when
    resident_corpus names that Model's requests; without one the Model is alone."""
    from urllib.parse import quote
    verb,state={'ram':('park','retained'),'disk':('unload','unloaded')}[storage]
    # The activation corpus is a FIXED set of wake cases, and its count is what a sample must complete.
    # `resident_corpus` is the other Model's traffic and never measures this activation.
    corpus=activation_corpus
    cases=len([line for line in Path(corpus).read_text().splitlines() if line.strip()]) if corpus else None
    result=dict(diagnostic=True,storage=storage,samples=[],
        boundary='Control POST to ready and to first observed HTTP token; includes client launch and fresh prefill. '+
            ('Another configured Model serves after deactivation and before each activation. ' if resident_corpus else 'No other Model serves between activations. ')+
            'Object bytes are global owner snapshots, not a capacity maximum.')
    try:
        for index in range(samples):
            active,_=model_state(control,target,'ready',timeout)
            model=next(row for row in active['models'] if row['id']==target)
            suffix='/'+quote(target) if model.get('instance') else ''
            row=dict(sample=index,before=active);result['samples'].append(row)
            begin=time.monotonic_ns();control('POST','/modelos/control/'+verb+suffix)
            row['inactive'],row['deactivation_completion_observation']=model_state(control,target,state,timeout)
            row['deactivate_to_inactive_ns']=time.monotonic_ns()-begin
            save(job/'activation-cost.json',result)
            row['resident_traffic']=requests('activation-'+str(index)+'-resident',resident_corpus) if resident_corpus else None
            begin=time.monotonic_ns();row['activation_begin_ns']=begin
            save(job/'activation-cost.json',result)
            control('POST','/modelos/control/load'+suffix)
            row['ready'],row['activation_completion_observation']=model_state(control,target,'ready',timeout)
            row['activate_to_ready_ns']=time.monotonic_ns()-begin
            name='activation-'+str(index)+'-loaded'
            # A wake is proved by completed Requests. Without its own corpus this replayed the scene's whole
            # trace -- 178 requests per activation sample -- and then compared that count to the sample's cases.
            row['cases']=cases
            row['traffic']=requests(name,corpus) if corpus else requests(name)
            observed=[json.loads(line) for line in (job/(name+'-observed.jsonl')).read_text().split('\n') if line.strip()]
            tokens=[item['first_token_monotonic_ns'] for item in observed if item.get('first_token_monotonic_ns')]
            row['activate_to_first_token_ns']=min(tokens)-begin if tokens else None
            row['observed']=observed
            save(job/'activation-cost.json',result)
        return result
    finally:
        save(job/'activation-cost.json',result)


def _copy_model_ids(corpus, copies):
    """Bind private copies to the actual replay IDs; the first ID uses default."""
    rows=[json.loads(line) for line in Path(corpus).read_text().split('\n') if line.strip()]
    if rows and all('model_id' not in row for row in rows):
        # A single-agent trace uses the client's default identity (""). Its
        # configured copies are resident controls, not extra traffic or agents.
        return [str(index+1) for index in range(copies)]
    ids = sorted({row['model_id'] for row in rows})
    if len(ids) != copies + 1:
        raise ValueError('Scene requires one traffic-bearing logical model per private copy plus the default')
    return ids[1:]


def _copy_path(source, model, shares, classes=None):
    """Carry class and optional share before the new Instance's activation."""
    path = '/modelos/control/copies/post'
    if source is not None:
        path += '/' + str(source)
    classes = classes or {}
    if model in classes or model in shares:
        workload_class = classes.get(model, 'latency')
        path += ('/' if source is not None else '/class/') + workload_class
        if model in shares:
            path += '/' + str(operator.index(shares[model]))
    return path


def _post_traffic_stats(control):
    """The owner's stats after the traffic, or empty ones and the failed read.

    They are a diagnostic of the run, not the run: a read the owner answers
    late keeps the measured requests standing, and the failure is recorded
    (quotes 157-158: a run counts when its requests complete).
    """
    try:
        return control('GET', '/modelos_stats'), control('GET', '/modelos/control/stats'), None
    except RuntimeError as error:
        return {}, {}, repr(error)


def _wait_copy(control, op, timeout, poll_seconds=.1):
    """Poll one posted copy until it is Ready, has failed, or the readiness deadline passes.

    Returns the last load reply; a post the owner refused carries no
    operation and is returned as it is.
    """
    if 'operation' not in op:
        return op
    started = time.monotonic()
    while True:
        op = control('GET', '/modelos/control/loads/%d' % op['operation'])
        if op['state'] in ('ready', 'failed') or time.monotonic() - started >= timeout:
            return op
        time.sleep(poll_seconds)



def _wait_copies(control, operations, deadline, poll_seconds=.1):
    """Poll all already-posted copies against one absolute readiness deadline."""
    pending = {i for i, op in enumerate(operations)
               if 'operation' in op and op.get('state') not in ('ready', 'failed')}
    while pending and time.monotonic() < deadline:
        for index in tuple(pending):
            if time.monotonic() >= deadline:
                break
            op = control('GET', '/modelos/control/loads/%d' % operations[index]['operation'])
            operations[index] = op
            if op.get('state') in ('ready', 'failed'):
                pending.remove(index)
        if pending:
            time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
    return operations


def _activate_copies(control, sources, copy_ids, shares, classes, cfg, job, deadline):
    """Post every copy before waiting; a blocked copy cannot hold later posts."""
    posted = [(source, model) for source, model, _ in sources]
    posted += [(None, model) for model in copy_ids]
    operations = [control('POST', _copy_path(source, model, shares, classes))
                  for source, model in posted]
    if not any(op.get('accepted') is False or op.get('state') == 'failed' for op in operations):
        operations = _wait_copies(control, operations, deadline)
    instances, unready, bindings = {}, [], []
    snapshot = control('GET', '/modelos/control/stats') if sources else {'models': []}
    for (source, model), op in zip(posted, operations):
        if op.get('state') != 'ready' or not op.get('instance'):
            _keep_unready(instances, unready, model, op)
            continue
        instances[model] = op['instance']
        published = 'native-copy-%d' % op['instance']
        row = next((r for r in snapshot['models'] if r['id'] == published), {})
        bindings.append(dict(model=model, source=source, published=published,
                             bound_image=row.get('image'), operation=op))
    save(job/'copies.json', dict(instances=instances, unready=unready,
        source_copies=len(sources), bindings=bindings,
        operations=[dict(model=model, source=source, reply=op)
                    for (source, model), op in zip(posted, operations)],
        readiness_deadline_monotonic=deadline,
        boundary='All copies posted before polling; one setup deadline. Registered unready traffic remains offered; refused or unregistered copies fail setup.'))
    failures = [row for row in unready if row['state'] == 'failed' or not row['instance']]
    if failures:
        raise RuntimeError('Copy setup failed: ' + json.dumps(failures))
    return instances


def _keep_unready(instance_of, unready, model, op):
    """Record a copy that is not Ready at the readiness deadline; its traffic stays its own.

    Its requests are misses of the run, not a void run (quotes 157-158). They
    go to the copy's own registered Instance, which may still become Ready
    while the trace plays. Refused copies and copies without an Instance fail
    setup after the diagnostic has been saved.
    """
    unready.append(dict(model=model, operation=op.get('operation'), state=op.get('state'),
                        status=op.get('status'), instance=op.get('instance')))
    if op.get('instance'):
        instance_of[model] = op['instance']


def _model_vram_shares(control, shares, names, timeout=0, poll_seconds=.1):
    """Write existing Instance placement intent and retain its frozen reply.

    The first Instance can be Ready while later Images still activate, so a
    model the Instance snapshot does not list yet is waited for until the
    scene's readiness deadline, as `_source_copies` waits for later sources.
    """
    if not shares:
        return []
    deadline = time.monotonic() + timeout
    while True:
        instances = {row['id']: row['instance'] for row in control('GET', '/modelos/control/stats')['models']}
        missing = [names.get(model, model) for model in shares if names.get(model, model) not in instances]
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Scene names model %s for a VRAM share and the guest lists %s after the readiness wait'
                               % (missing[0], sorted(instances)))
        time.sleep(poll_seconds)
    replies = []
    for model, value in shares.items():
        instance = instances[names.get(model, model)]
        value = operator.index(value)
        reply = control('POST', '/modelos/control/vram-share/%d/%d' % (instance, value))
        replies.append(dict(model=model, instance=instance, bytes=value, reply=reply))
    return replies


def _bind_original_models(control, cfg, excluded, deadline, poll_seconds=.1):
    """Resolve named boot Instances after registration, without requiring Ready."""
    scene = cfg['scene']
    instances = dict(scene.get('model_instances') or {})
    wanted = {model: name for model, name in (scene.get('model_names') or {}).items()
              if model not in excluded and model not in instances}
    while wanted:
        rows = {row['id'].casefold(): row for row in control('GET', '/modelos/control/stats')['models']}
        for model, name in tuple(wanted.items()):
            row = rows.get(name.casefold())
            if row and row.get('instance'):
                instances[model] = row['instance']
                del wanted[model]
        if not wanted:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Scene models never registered: ' + json.dumps(wanted))
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
    scene['model_instances'] = instances


def _source_copies(control, wanted, job, timeout=0, poll_seconds=.1):
    """Resolve each scene-named model Image device to the runtime's own source token.

    `POST /modelos/control/copies/post/<source>` takes a source token, which is `slot+1`
    (`os/platform/image.c:268`), never the device number the scene thinks in. The token moves with the
    segment layout, so read it from the guest's enumeration instead of writing a number down. Returns
    `(source, model, row)` per Image, in the scene's order.
    """
    # The first Instance can be Ready while later catalogue sources are still
    # starting. Enumeration is progressive; a missing later source is not a
    # permanent absence until the scene's existing readiness deadline expires.
    deadline=time.monotonic()+timeout
    observed=None
    while True:
        enumeration = control('GET', '/modelos/control/native-images')
        by_device = {int(row['device']): row for row in enumeration.get('native_sources') or []}
        if job is not None and enumeration!=observed:
            with (job/'source-enumerations.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(observed_monotonic=time.monotonic(),**enumeration))+'\n')
        observed=enumeration
        missing=[device for device in wanted.values() if int(device)not in by_device]
        if not missing:break
        if time.monotonic()>=deadline:
            raise RuntimeError('Scene names model Image device %s and the guest has %s after source readiness wait'
                               % (missing[0], sorted(by_device)))
        time.sleep(poll_seconds)
    rows = []
    for model, device in wanted.items():
        row = by_device[int(device)]
        rows.append((int(row['source']), model, row))
    if job is not None:
        save(job/'native-sources.json', dict(enumerated=enumeration.get('native_sources'), scene=wanted))
    return rows


def _model_routes(base, cases, cfg, models=()):
    """Keep logical trace identity separate from native Image and Instance.

    A direct URL selects each Instance. Homogeneous copies share the actual
    Image name in their HTTP body; the original logical IDs stay in Case rows.
    With a runtime snapshot, resolve exact model names and the scene's default
    to their actual Instance paths. JSON body names do not select a ModelOS
    Instance; unqualified /generate otherwise chooses the registry HEAD.
    """
    scene = cfg.get('scene') or {}
    instances = scene.get('model_instances') or {}
    served = {row['id'].casefold(): row for row in models}
    routes = {}
    if scene.get('unregistered_models'):
        raise RuntimeError('Scene models have no registered Instance: ' + json.dumps(scene['unregistered_models']))
    for row in cases:
        model_id = row.get('model_id','')
        instance = instances.get(model_id)
        url = '%s/generate/%s' % (base, instance) if instance is not None else base + '/generate'
        # The text component selects an Image by its actual model name.
        # Logical trace IDs remain in each Case; Instance identity is its URL. A many-model scene whose
        # Instances carry DIFFERENT Images names each one in `model_names`; without that, `scene.model`
        # is the single Image every Instance shares, which is the homogeneous case.
        target = (scene.get('model_names') or {}).get(model_id)
        if target is None:
            target = scene.get('model', model_id) if scene.get('copies') or instance is not None or 'model_id' not in row else model_id
        if instance is None and served:
            selected = served.get(str(target).casefold())
            if selected is None and model_id not in (scene.get('model_names') or {}):
                selected = served.get(str(scene.get('model', '')).casefold())
            if selected is None:
                raise ValueError('Scene model %r is not a registered Image: %s' % (target, sorted(served)))
            instance = selected['instance']
            target = selected['id']
            url = '%s/generate/%s' % (base, instance)
        routes[model_id] = dict(url=url, model=target)
    return routes



@contextmanager
def _client_teardown(child):
    """Reap the existing client before the containing guest context exits."""
    try:
        yield
    finally:
        if child is not None:
            stop_group(child)


def _scene_client(command, vm, log):
    """A stopped guest ends its owned replay client, including grandchildren."""
    with client_group(command, stdout=log, stderr=subprocess.STDOUT) as child:
        while True:
            status = vm.poll()
            if status is not None:
                raise RuntimeError('Scene guest exited%d while its replay client was active' % status)
            try:
                return child.wait(timeout=.05)
            except subprocess.TimeoutExpired:
                pass


def closed_loop(job, inputs, cfg, vm, instance_of, base, served_names=None, client=None, control=None):
    """The standard closed batch, five repeats, routed to the Instance a scene selected.

    `perf_client.py` is the client the standard closed measurements already use: it reads `closed_shapes`
    and `closed_repeats`, invokes the stock `one_batch_server.run_one_case(batch_size=len(cases))` through
    `eval.boundary.measure`, and gates every stream against the original worker's reference. Two
    things make it reach a SELECTED Instance rather than the default:

    - `http_endpoint=/generate/<id>` -- `perf_client.py:102-117` wraps `requests.post` to rewrite the final
      `/generate`, after `boundary.measure`'s own payload/text wrapper, so the payload accounting is the
      stock accounting and only the URL moves.
    - `model_name` is the Image the Instance actually carries (`Qwen3-8B`), taken from the scene's
      `model_names`, not the carrier's default.
    """
    routes = dict(instance_of or {})
    for model, instance in (cfg['scene'].get('model_instances') or {}).items():
        routes.setdefault(model, instance)
    if not routes:
        # A single-model scene names no Instance because it does not need to:
        # the boot created one and its row says which. Read it rather than
        # demanding the configuration spell out a number the configuration
        # cannot know. `control` is this scene's own connection.
        stats = control('GET', '/modelos/control/stats') if control else {}
        model = cfg['scene'].get('closed_model') or cfg['scene'].get('model')
        rows = [row for row in stats.get('models') or [] if row.get('instance')]
        chosen = next((row for row in rows if row['id'] == model), rows[0] if rows else None)
        if chosen is None:
            raise ValueError('A closed batch needs the Instance it should be routed to')
        routes[chosen['id']] = chosen['instance']
    # One HTTP endpoint cannot fan out, and the standard closed measurement is one model. The scene names it.
    model = cfg['scene'].get('closed_model') or next(iter(routes))
    if model not in routes:
        raise ValueError('closed_model %r is not an Instance this scene activated: %s' % (model, sorted(routes)))
    instance = routes[model]
    # The Image the selected Instance actually carries: the scene's `model_names` maps a logical model to
    # the Image name its Instance holds, and the carrier's `model` is only a fallback.
    names = dict(cfg['scene'].get('model_names') or {})
    names.update(served_names or {})
    served = names.get(model) or model
    current = dict(cfg, engine='modelos', protocol='sglang', model=served,
                   url=base + '/generate', http_endpoint='/generate/%d' % instance,
                   corpus=cfg['corpus'],
                   # The standard client copies `reference_corpus` into the job and, for a engine that is
                   # not ModelOS, builds an open pool from `open_shapes`. This scene measures the closed
                   # batch only, so the original corpus is the reference and both open knobs are empty.
                   reference_corpus=cfg.get('reference_corpus') or cfg['corpus'],
                   open_rates=[], open_shapes=[])
    # The standard client reads `job.json`; this job runs one closed batch, so the closed configuration
    # replaces the replay configuration the scene wrote.
    save(job / 'job.json', current)
    log_path = job / 'closed.log'
    # A stale result from an earlier attempt would pass a child that exited nonzero, so the result file
    # must be written by THIS child. a lane Turn90: the Popen child also outlived a readiness or guest
    # exception and kept running. `client_group` stops the whole group in its `finally`, so neither can
    # happen, and the log is still retained.
    done = job / 'client-done.json'
    done.unlink(missing_ok=True)
    chosen = Path(client) if client else Path(__file__).with_name('perf_client.py')
    with log_path.open('w') as log, client_affinity():
        with client_group([cfg['python'], str(chosen), str(job)], stdout=log, stderr=subprocess.STDOUT,
                          env=dict(os.environ)) as child:
            deadline = time.monotonic() + 180
            while not (job / 'client-ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Closed client failed initialization: ' + log_path.read_text(errors='replace')[-2000:])
                time.sleep(.05)
            # The client waits for this receipt before issuing anything, so a helper that never writes it
            # hangs the run with no error (measured: job ...1794629599045049751). Same fields the ordinary
            # adapter writes (perf.py:680) and the same readiness check.
            deadline = time.monotonic() + cfg.get('ready_timeout_s', 600)
            while True:
                try:
                    with urllib.request.urlopen(urllib.request.Request(base + '/modelos/control/stats'), timeout=5) as reply:
                        if reply.status == 200:
                            break
                except (OSError, ValueError):
                    if vm.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('Closed client readiness failed; see closed.log')
                time.sleep(.2)
            save(job / 'client-start.json',
                 dict(base=base, served_model=served,
                      qemu_pids=[vm.pid, *map(int, vm.record['vhost_threads'])],
                      launcher=str(vm.run_dir / 'launcher.json')))
            while child.poll() is None:
                if vm.poll() is not None:
                    raise RuntimeError('Scene guest exited%d during the closed batch' % vm.poll())
                time.sleep(.05)
            code = child.returncode
    if code:
        raise RuntimeError('Closed client exited%d; see %s' % (code, log_path))
    if not done.exists():
        raise RuntimeError('Closed client wrote no result: ' + log_path.read_text(errors='replace')[-2000:])
    result = json.loads(done.read_text())
    save(job / 'closed.json', dict(model=model, instance=instance, served_model=served, result=result))
    return result


def scene(job, inputs, cfg):
    """One configured ModelOS Request scene, using the canonical compiled client.

    Activation and measured traffic are separate. No component, CPU or GPU
    suite runs ahead of measurement; all actual outputs/counters are retained.
    """
    import http.client
    from eval.counters import decode, decode_instances

    disk = Path(inputs['build']['disk'])
    target = cfg['scene']['model']
    data_disks=cfg.get('data_disks')
    if data_disks is None:data_disks=inputs['build'].get('model_disks',[])
    from eval.scene_prefix import cache_disks, probe as prefix_probe
    prefix_function = cfg.get('prefix_function')
    writable_disks = cache_disks(job, prefix_function)
    with launch(['qemu-system-x86_64'], job / 'guest',
            profile=cfg.get('profile', 'small'), timing_disk=disk,
            firmware_disk=disk, nvme=True, lock_held=True,
            role_memory_mib=requested_role_memory(inputs['build']),
            data_disks=[entry['path'] for entry in data_disks],
            writable_disks=writable_disks) as vm, closing(
                http.client.HTTPConnection(vm.host, cfg.get('port', 8000), timeout=30)) as connection:
        def control(method, path):
            try:
                try:
                    connection.request(method, path, body=b'')
                    response = connection.getresponse(); data = response.read()
                except (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected):
                    # The owner closes a keep-alive idle for 30 s, as a long
                    # measured scene leaves this one; open a new connection.
                    connection.close()
                    connection.request(method, path, body=b'')
                    response = connection.getresponse(); data = response.read()
                if response.status not in (200, 202):
                    raise RuntimeError('%s %s returned%d: %s' % (method, path, response.status, data.decode(errors='replace')))
                return json.loads(data)
            except OSError as error:
                # The owner answers every control request from its one loop, so a
                # silent owner is a stopped loop: three CPU states a second apart
                # show where every vCPU is (RQ1 count-16 window300 stopped in setup
                # twice, bench-rq1-count-16-modelos-window300-1795903065024024479).
                states = []
                for _ in range(3):
                    try:
                        states.append(vm.qmp('human-monitor-command', {'command-line': 'info registers -a'}))
                    except Exception as qmp_error:
                        states.append({'qmp_error': repr(qmp_error)})
                    time.sleep(1)
                (vm.run_dir / 'control-timeout-registers.json').write_text(json.dumps(states))
                raise RuntimeError('Scene control %s %s failed: %r' % (method, path, error)) from error

        deadline = time.monotonic() + cfg.get('ready_timeout_s', 600)
        while 'SERVE_READY port=8000' not in (vm.run_dir/'eval-boot.log').read_text(errors='replace'):
            if vm.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('Scene owner did not become ready; see guest/eval-boot.log')
            time.sleep(.1)
        from urllib.parse import quote
        before = control('GET', '/modelos/control/stats')
        for identity in cfg['scene'].get('unload_models', []):
            # HTTP readiness precedes activation. Unload is legal only once
            # this named Instance has actually bound its model; a refused
            # command does not become pending merely because HTTP was 200.
            row=next((row for row in before['models'] if row['id']==identity),None)
            if row is not None and row['state']=='unloaded':continue
            before,_=model_state(control,identity,'ready',max(0, deadline - time.monotonic()))
            # The unscoped route selects registry insertion order rather than
            # the Image the scene named.
            path = '/modelos/control/unload/' + quote(identity)
            reply=control('POST',path)
            with (job/'lifecycle-controls.jsonl').open('a') as record:
                record.write(json.dumps(dict(model=identity,method='POST',path=path,response=reply))+'\n')
            if reply.get('accepted') is False:
                raise RuntimeError('Scene unload refused: '+identity+' '+json.dumps(reply))
            while True:
                before=control('GET','/modelos/control/stats')
                state=next(row['state'] for row in before['models'] if row['id']==identity)
                if state=='unloaded':break
                if state=='failed' or vm.poll() is not None or time.monotonic()>=deadline:
                    raise RuntimeError('Scene model unload failed: '+identity+' '+state)
                time.sleep(.1)
        active=before
        for identity in [*cfg['scene'].get('load_models',[]),target]:
            # A row can be absent until the boot registers that Image, so
            # read it tolerantly: an absent row is waited out below.
            model=next((row for row in active['models'] if row['id']==identity),None)
            if model is not None and model['state']!='ready':
                control('POST','/modelos/control/load/'+quote(identity))
            active,_=model_state(control,identity,'ready',max(0, deadline - time.monotonic()))
            save(job/'activation.json',dict(before=before,after=active,target=target))
        # Copies for the many-model host: each is admitted from the same immutable Image with its own private
        # weights and KV. `copies/post` takes no body (http-owner.c:548) and its reply carries the admitted
        # `instance`. It runs AFTER the default model is ready: a copy admitted onto an engine with no model bound
        # is accepted, reports ready, and then rejects every Request with EINVAL (measured: SERVE_READY mm=none,
        # four instances, 16 MODEL_REQUEST_ERROR -22).
        #
        # A heterogeneous scene needs the same thing from a DIFFERENT Image. `POST
        # /modelos/control/copies/post/<source>` activates one from a numbered native source
        # (`activation-control.h:52` -> `mos_engine_native_copy_from_post(source-1, ...)`), where the
        # source is the runtime's own slot for that Image. `source_copies` maps a logical model to
        # that slot, so one guest runs an Instance per Image with each request carrying its own
        # Image name (`model_names`).
        copies = int(cfg['scene'].get('copies') or 0)
        instance_of = {}
        copy_ids = _copy_model_ids(cfg['corpus'], copies) if copies else []
        #
        # The scene names the DEVICE of each Image (`source_copies: {model: device}`); the runtime's
        # source token is not the device, so resolve it from the runtime's own enumeration rather than
        # hardcoding a number that moves with the segment layout. `native-images` reports
        # {source, slot, device, bytes} per Image, where `source` is slot+1 (image.c:268).
        wanted = cfg['scene'].get('source_copies') or {}
        shares = cfg['scene'].get('vram_shares') or {}
        existing_shares = {model: value for model, value in shares.items() if model not in wanted and model not in copy_ids}
        share_replies = _model_vram_shares(control, existing_shares, cfg['scene'].get('model_names') or {},
                                           max(0, deadline - time.monotonic()))
        if share_replies:
            save(job/'vram-shares.json', dict(controls=share_replies, boundary='Existing Instance placement intent; no immediate resident-group migration is implied. Copy shares are passed with queued creation.'))
        _bind_original_models(control, cfg, set(wanted) | set(copy_ids), deadline)
        source_copies = _source_copies(control, wanted, job,max(0, deadline - time.monotonic())) if wanted else []
        instance_of = _activate_copies(control, source_copies, copy_ids, shares,
            cfg['scene'].get('instance_classes'), cfg, job, deadline)
        if cfg['scene'].get('instance_classes'):
            current = control('GET', '/modelos/control/stats')
            bindings = []
            for model, requested in cfg['scene']['instance_classes'].items():
                identity = cfg['scene'].get('model_names', {}).get(model, model)
                row = next((r for r in current['models'] if r['id'] == identity), {})
                instance = instance_of.get(model, row.get('instance'))
                reply = control('GET', '/modelos/control/class/%d' % instance) if instance else None
                bindings.append(dict(model=model, instance=instance, requested=requested, reply=reply))
            save(job/'instance-classes.json', dict(bindings=bindings,
                boundary='Class selected at copy creation; these are actual owner class/channel replies, not a request to migrate a retained binding.'))
        if instance_of:
            # Merge rather than replace: a scene may name some Instances itself (a source copy's number is
            # only known after activation) and let activation fill the rest.
            merged = dict(cfg['scene'].get('model_instances') or {})
            for model, instance in instance_of.items():
                if instance is not None:
                    merged[model] = instance
            cfg['scene']['model_instances'] = {k: v for k, v in merged.items() if v is not None}
        if not cfg['scene'].get('model_instances'):
            cfg['scene'].pop('model_instances', None)
        if cfg['scene'].get('policy'):
            instance = next(row['instance'] for row in active['models'] if row['id'] == target)
            selection = control('POST', '/modelos/control/policy/%d/%s' % (instance, cfg['scene']['policy']))
            # The reply is the policy and the placement table the Instance
            # now holds, which is what the results line records.
            save(job/'policy.json', selection)
        control('POST', '/modelos_profile/reset')
        profile_start = control('GET', '/modelos/control/stats')
        save(job/'profile-start.json', profile_start)
        cases = [json.loads(line) for line in Path(cfg['corpus']).read_text().split('\n') if line.strip()]
        # A closed corpus carries `shape`/`input_ids`/`references` and NO per-row `model_id`: the batch is one
        # model by construction, and the standard closed client selects rows by shape. A replay maps each row
        # to its own Instance, so only a replay corpus needs routes (a lane Turn88's B16 scenes are closed).
        closed_batch = bool(cfg.get('closed_shapes'))
        base = 'http://%s:%d' % (vm.host, cfg.get('port', 8000))
        # A closed scene does no replay setup at all: its corpus has `shape`/`input_ids`/`references` and
        # neither `arrival_ns` nor `model_id`, so building replay routes or a replay config would fail on
        # the very corpus the standard closed client consumes (a lane Turn88).
        config = None if closed_batch else dict(engine='modelos', protocol='sglang', model=target,
            url=base+'/generate', replay=cfg['corpus'],
            # A recorded trace keeps its arrival SHAPE when every arrival and the duration are scaled by the
            # same factor (eval/loadgen/client.py, the replay scale). A scene that wants a bounded diagnostic -- the qwen4 hour
            # trace starts at 166 s and spans 3592 s, so a few minutes of it is almost entirely idle -- sets
            # `replay_time_scale` and states that the arrivals are compressed, not that the trace was shortened.
            replay_time_scale=float(cfg['scene'].get('replay_time_scale') or 1),
            # Recorded agents: each client's next turn waits for its last answer.
            closed_clients=bool(cfg['scene'].get('closed_clients')),
            think_s=float(cfg['scene'].get('think_s') or 0),
            # Per-model TTFT and time-a-token targets times one scale (RQ1); the client judges and
            # sends each request's deadline by them. Absent, the fixed interactive/server tiers stand.
            slo=cfg['scene'].get('slo'),
            model_map=_model_routes(base, cases, cfg, profile_start['models']),
            allow_missing_reference=True, capture_reference=True, diagnostic=True,
            timeout_ms=cfg.get('request_timeout_ms', 120000),
            launcher_manifest=str(vm.run_dir/'launcher.json'),
            qemu_pids=[vm.pid, *map(int, vm.record['vhost_threads'])],
            output=str(job/'requests.json'), raw_output=str(job/'observed.jsonl')) if not closed_batch else None
        # A closed scene's measurement is the standard client's batch, so the
        # replay configuration above is `None`; an activation or parking
        # sample still issues its own replay corpus through this client, and
        # it needs a base configuration of its own. `closed_batch` only
        # decides how the ROUTES are built, not whether a sample may run.
        sample_base = config if config is not None else dict(
            engine='modelos', protocol='sglang', model=target, url=base+'/generate',
            allow_missing_reference=True, diagnostic=True,
            timeout_ms=cfg.get('request_timeout_ms', 120000),
            launcher_manifest=str(vm.run_dir/'launcher.json'),
            qemu_pids=[vm.pid, *map(int, vm.record['vhost_threads'])])
        def requests(name,corpus=None,**options):
            current=dict(sample_base,output=str(job/(name+'.json')),raw_output=str(job/(name+'-observed.jsonl')))
            current.update(options)
            if corpus is not None:
                current['replay']=corpus
                rows=[json.loads(line) for line in Path(corpus).read_text().split('\n') if line.strip()]
                current['model_map']=_model_routes(base, rows, cfg, active['models'])
            path=job/(name+'-config.json');save(path,current)
            log_path=job/(name+'.log')
            with log_path.open('w') as log, client_affinity():
                code=_scene_client([str(job/'loadgen'),str(path)],vm,log)
            if code:
                raise RuntimeError('Scene client exited%d (%s): %s' %
                    (code,log_path,log_path.read_text(errors='replace')[-3000:]))
            return json.loads(Path(current['output']).read_text())
        closed = None
        windows = cfg['scene'].get('windows')
        if windows:
            measured = dict(pass_=True, windows=[])
            bound = dict(cfg['scene'].get('model_instances') or {})
            last_shares = dict(cfg['scene'].get('vram_shares') or {})
            copy_specs = {model: (source, cfg['scene'].get('instance_classes', {}).get(model),
                                 last_shares.get(model, 0)) for source, model, _ in source_copies}
            last_limits = {}
            for index, window in enumerate(windows):
                if window.get('instances'):
                    cfg['scene'].update({key: dict(value) for key, value in window['instances'].items()})
                    point_due = time.monotonic() + cfg.get('ready_timeout_s', 600)
                    shares = cfg['scene']['vram_shares']
                    classes = cfg['scene']['instance_classes']
                    setup = job/('window-%d-setup' % index); setup.mkdir()
                    with (setup/'setup-events.jsonl').open('a', buffering=1) as journal:
                        journal.write(json.dumps(dict(event='begin', label=window['label'], at_ns=time.monotonic_ns()))+'\n')
                        while True:
                            active = control('GET', '/modelos/control/stats')
                            rows = {row['instance']: row for row in active['models']}
                            if all(rows.get(instance, {}).get('live') == 0 for instance in bound.values()):
                                break
                            if time.monotonic() >= point_due:
                                raise RuntimeError('Previous window requests did not drain: '+window['label'])
                            time.sleep(.1)
                        journal.write(json.dumps(dict(event='drained', at_ns=time.monotonic_ns(),
                            models=[rows[instance] for instance in bound.values()]))+'\n')
                        sources = _source_copies(control, cfg['scene']['source_copies'], setup,
                            max(0, point_due-time.monotonic())) if cfg['scene']['source_copies'] else []
                        desired = {model: (source, classes.get(model), shares.get(model, 0))
                                   for source, model, _ in sources}
                        retiring = {model: bound[model] for model, spec in copy_specs.items()
                            if desired.get(model) != spec or rows[bound[model]]['state'] not in ('ready', 'parked')}
                        pending = set(retiring.values()); accepted = set()
                        while pending:
                            rows = {row['instance']: row for row in control('GET', '/modelos/control/stats')['models']}
                            for instance in tuple(pending):
                                row = rows.get(instance, {})
                                if row.get('state') == 'unloaded' and row.get('live') == 0:
                                    journal.write(json.dumps(dict(event='unloaded', at_ns=time.monotonic_ns(), model=row))+'\n')
                                    pending.remove(instance)
                                elif row.get('live') == 0 and instance not in accepted:
                                    reply = control('POST', '/modelos/control/unload/%d' % instance)
                                    journal.write(json.dumps(dict(event='unload', at_ns=time.monotonic_ns(), instance=instance, reply=reply))+'\n')
                                    if reply.get('accepted') is not False: accepted.add(instance)
                            if pending:
                                if time.monotonic() >= point_due:
                                    raise RuntimeError('Copies did not publish unloaded/live=0: '+str(sorted(pending)))
                                time.sleep(.1)
                        for model in retiring:
                            del bound[model]; del copy_specs[model]
                        cfg['scene']['model_instances'] = {model: bound[model] for model in copy_specs}
                        _bind_original_models(control, cfg, set(cfg['scene']['source_copies']), point_due)
                        limits = {instance: shares.get(model, 0) for model, instance in cfg['scene']['model_instances'].items()
                                  if model not in copy_specs}
                        if limits != last_limits:
                            for instance, value in [*( (instance, 0) for instance in last_limits), *limits.items()]:
                                reply = control('POST', '/modelos/control/vram-share/%d/%d' % (instance, value))
                                journal.write(json.dumps(dict(event='share', at_ns=time.monotonic_ns(), instance=instance, bytes=value, reply=reply))+'\n')
                        missing = [row for row in sources if row[1] not in copy_specs]
                        if missing:
                            added = _activate_copies(control, missing, [], shares, classes, cfg, setup, point_due)
                            cfg['scene']['model_instances'].update(added)
                        bound = dict(cfg['scene']['model_instances']); copy_specs = desired; last_limits = limits
                        active = control('GET', '/modelos/control/stats')
                        journal.write(json.dumps(dict(event='end', at_ns=time.monotonic_ns(),
                            bindings=bound, copy_specs=copy_specs, models=active['models']))+'\n')
                row = requests('window-%d' % index, window['corpus'],
                    **{key: window[key] for key in ('slo', 'closed_clients', 'timeout_ms') if key in window})
                measured['windows'].append(dict(label=window['label'], measurements=row))
                measured['pass_'] &= row.get('complete') == row.get('requests')
                save(job/'window-results.json', measured)
        elif closed_batch:
            # A closed scene's measurement IS the batch; the replay below would be a second, different
            # measurement wearing the scene's name, and its 16 rows are not the batch's inputs.
            measured = dict(pass_=True, boundary='closed batch only; the replay is not run for this scene')
        else:
            measured = requests('requests')
        prefix_result = None
        if prefix_function is not None:
            prefix_result = prefix_probe(job, prefix_function, cases, target,
                control, requests, model_state, cfg.get('ready_timeout_s', 600),
                sample_base['model_map'])
        if closed_batch:
            # A closed-loop batch is NOT a replay: the standard client issues the whole batch at one
            # instant, repeats it, and compares each stream against the original worker's reference.
            # The compiled loadgen replays arrivals (`replay`) and knows nothing about closed_shapes,
            # so routing a B16 batch through it produced 16 sequential arrivals and one repeat --
            # sequential open traffic wearing a closed batch's name (a lane Turn88).
            closed = closed_loop(job, inputs, cfg, vm, instance_of, base,
                                 served_names=cfg['scene'].get('model_names') or {}, control=control)
        parking=None
        if cfg['scene'].get('park_samples'):
            corpus=cfg['scene'].get('park_corpus') or cfg['scene'].get('reference_corpus')
            if not corpus:
                raise ValueError('A parking scene needs park_corpus: the traffic a wake must complete')
            parking=parked_cost(control,requests,target,cfg['scene']['park_samples'],job,
                cfg.get('ready_timeout_s',600),corpus)
        activation=None
        if cfg['scene'].get('activation_samples'):
            activation=activation_cost(control,requests,target,cfg['scene'].get('resident_corpus'),
                cfg['scene']['activation_samples'],cfg['scene']['activation_storage'],job,cfg.get('ready_timeout_s',600),
                cfg['scene'].get('activation_corpus'))
        stats, management, stats_error = _post_traffic_stats(control)
        scoped = decode_instances(profile_start.get('instance_profiles', []),
                                  management.get('instance_profiles', []))
        save(job/'profile.json', dict(stats=stats, counters=decode(stats),
                                    instance_profiles=scoped, management=management, stats_error=stats_error))
        # A closed batch's verdict is the standard client's own: it gates every stream against the
        # original worker's reference and reports what completed of what was issued. A replay's is the
        # completeness comparison. Never let the replay stub decide a closed scene's pass.
        closed_pass = measured.get('pass_') if windows else None
        if closed is not None:
            closed_pass = closed.get('pass_') is True
        if windows:
            closed_pass = measured['pass_'] and closed_pass is not False
        return dict(pass_=(closed_pass if closed_pass is not None else measured.get('complete')==len(cases)) and (parking is None or all(row['traffic']['complete']==parking['cases'] for row in parking['samples'])) and (activation is None or all(row['traffic']['complete']==row['cases'] and (row['resident_traffic'] is None or row['resident_traffic']['complete']==row['resident_traffic']['requests']) for row in activation['samples'])), diagnostic=True,
            measurements=measured, counters=decode(stats),instance_profiles=scoped,stats_error=stats_error,parking=parking,activation=activation,
            # Which Image each Instance bound, independent of whether traffic finished: a copy that loaded and
            # then failed to forward still has a `bound_image`, and that is the fact the images table reports.
            copies=json.loads((job/'copies.json').read_text()) if (job/'copies.json').is_file() else None,
            prefix_function=prefix_result,
            closed=closed,
            boundary=('Original replay and separate post-replay prefix disk function probe; '
                'profile includes probe work, no performance qualification' if prefix_result is not None else
                'Configured model traffic only, shared canonical owner and compiled HTTP client; activation excluded, other resident models listed in activation.json; request counts accepted and mismatches observed'))


def guest(job):
    import signal

    def interrupted(signum, frame):
        raise SystemExit(f"terminated by signal {signum}")

    for signum in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(signum, interrupted)
    inputs = json.loads((job / "inputs.json").read_text())
    cfg = inputs.get("perf") or inputs["lifecycle"]
    if (job / "perf-prepared.json").exists():
        cfg = dict(cfg, **json.loads((job / "perf-prepared.json").read_text()))
    result = dict(pass_=False, diagnostic=True)
    child = None
    try:
        verify(cfg)
        if cfg.get("scene"):
            result.update(scene(job, inputs, cfg))
            return 0 if result["pass_"] else 1
        keys = ["engine", "python", "oracle_provenance"]
        if not (cfg.get("replay") or cfg.get("replays") or cfg.get("lifecycle") or cfg.get("cold_sample")):
            keys += ["corpus", "long_corpus", "open_rates", "open_duration"]
        for key in keys:
            if key not in cfg:
                raise ValueError("Missing perf manifest field: " + key)
        if cfg["engine"] == "modelos" and not (
            cfg.get("reference_corpus") or cfg.get("replay") or cfg.get("replays") or cfg.get("cold_sample")
        ):
            raise ValueError("ModelOS perf requires own original-worker reference_corpus")
        config = dict(cfg)
        # A same-session interleaved pair may use one repeat per guest turn;
        # the ordinary plan run retains five closed and three open repeats.
        for name, default in (("open_repeats", 3), ("closed_repeats", 5)):
            repeats = config.setdefault(name, default)
            if type(repeats) is not int or repeats < 1:
                raise ValueError("Perf repeat count must be a positive integer: " + name)
        if cfg["engine"] == "modelos" and not cfg.get("payload"):
            config.setdefault("gpu_paths", inputs["build"].get("gpu_paths", []))
        config.setdefault("open_shapes", ["128/128", "mixed"])
        save(job / "job.json", config)
        # Start the exact same upstream one_batch_server client before boot;
        # a missing pinned Python/engine package fails instead of hanging a VM.
        client = Path(__file__).with_name("perf_client.py")
        with (job / "client.log").open("w") as log:
            own_descendants()
            child = subprocess.Popen(
                [cfg["python"], str(client), str(job)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ),
                start_new_session=True,
            )
            deadline = time.monotonic() + 120
            while not (job / "client-ready.json").exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Pinned client failed initialization; see client.log")
                time.sleep(0.1)
            modelos = cfg["engine"] == "modelos"
            payload = ["qemu-system-x86_64"] if modelos else cfg["payload"]
            disk_path = inputs["build"]["disk"] if modelos else cfg.get("disk")
            disk = Path(disk_path) if disk_path else None
            if cfg.get("cold_sample"):
                from eval.cold import sample_files
                result["cold_files"] = sample_files(cfg, payload, disk, job)
            with launch(
                payload,
                job / "guest",
                profile=cfg.get("profile", "small"),
                timing_disk=disk,
                lock_held=True,
                firmware_disk=disk if modelos else None,
                nvme=modelos,
                role_memory_mib=cfg.get("guest_memory_mib"),
                data_disks=[disk["path"] for disk in cfg.get("data_disks",[])],
            ) as vm, _client_teardown(child):
                base = f"http://{vm.host}:{cfg.get("port",8000)}"
                markers = None
                if cfg.get("cold_sample"):
                    from eval.cold import watch_markers, BOOT_MARKERS
                    watched = dict(BOOT_MARKERS)
                    if cfg["cold_sample"].get("process_marker"):
                        watched["server_process_start"] = cfg["cold_sample"]["process_marker"]
                    markers = watch_markers(vm.run_dir / "eval-boot.log", markers=watched)
                # A scene may need longer than the default to reach readiness:
                # several servers loading in turn, or a model whose JIT build is
                # slow. `ready_timeout_s` is the same key lifecycle scenes use.
                deadline = time.monotonic() + cfg.get('ready_timeout_s', 600)
                while True:
                    try:
                        if cfg["engine"].startswith("sglang") and not (cfg.get("cold_sample") or cfg.get("lifecycle")) and (
                            "The server is fired up and ready to roll!"
                            not in (vm.run_dir / "eval-boot.log").read_text(errors="replace")
                        ):
                            raise ValueError("SGLang model warmup is still running")
                        if cfg.get("lifecycle"):
                            ready=job/"lifecycle/ready.json"
                            if not ready.exists():raise ValueError("Lifecycle second engine still warming")
                            state=json.loads(ready.read_text())
                            if state.get("error"):raise RuntimeError("Lifecycle startup failed: "+state["error"])
                        if cfg["engine"] == "modelos" and not (cfg.get("cold_sample") or cfg.get("lifecycle")):
                            # HTTP readiness precedes activation; a warm-engine scene sends its first
                            # timed request only once every Instance has bound its model.
                            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                            with opener.open(base + "/modelos/control/stats", timeout=2) as reply:
                                states = [row["state"] for row in json.load(reply)["models"]]
                            if not states or "activating" in states:
                                raise ValueError("ModelOS Instance is still activating")
                        model = served_model(base, cfg)
                        break
                    except (OSError, ValueError, KeyError, IndexError, TypeError):
                        if vm.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(
                                "Perf HTTP readiness failed; see guest/eval-boot.log"
                            )
                        time.sleep(0.2)
                ready_ns = time.monotonic_ns()
                vm.verify()
                save(
                    job / "client-start.json",
                    dict(
                        base=base,
                        served_model=model,
                        qemu_pids=[vm.pid, *map(int, vm.record["vhost_threads"])],
                        launcher=str(vm.run_dir / "launcher.json"),
                        process_start_observed_monotonic_ns=(markers or {}).get("server_process_start"),
                    ),
                )
                with client_affinity():
                    while child.poll() is None:
                        if vm.poll() is not None:
                            raise RuntimeError("Guest exited during perf requests")
                        time.sleep(0.1)
                measured = json.loads((job / "client-done.json").read_text())
                if child.returncode or not measured["pass_"]:
                    raise RuntimeError(measured.get("error", "Benchmark client failed"))
                result.update(measured)
                if cfg.get("cold_sample"):
                    from eval.cold import phases
                    result["cold_start"]["cold_files"] = result["cold_files"]
                    result["cold_start"]["phases"] = phases((vm.run_dir / "eval-boot.log").read_text(errors="replace"))
                    resumed = vm.record["guest_resume_monotonic_ns"]
                    result["cold_start"]["host_markers_after_resume_ns"] = dict(
                        {name: at - resumed for name, at in markers.items()},
                        harness_ready=ready_ns - resumed)
    except BaseException as error:
        result["error"] = repr(error)
    finally:
        if child is not None:
            stop_group(child)
        if (job/'window-results.json').exists():
            result['windows'] = json.loads((job/'window-results.json').read_text())
        result["vendor_after"] = hex(vendor())
        if result["vendor_after"] == "0xffff":
            STOP.write_text("ModelOS real vendor ffff; last guest " + str(job) + "\n")
        save(job / "perf-done.json", result)
    return 0 if result["pass_"] else 1


if __name__ == "__main__":
    # The public entry point is ./modelos test perf; this is its flock child.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(guest(Path(sys.argv[1])))
