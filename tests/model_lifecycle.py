"""Two real Model Instances through the existing queued VM and compiled client.

This is a scene adapter, not a VM launcher or another load generator. Numerical
references remain observations; acceptance is complete requested token counts.
"""
import json
import subprocess
import time
import http.client
from pathlib import Path
from eval.result import save


def control(vm, method, path):
    connection = http.client.HTTPConnection(vm.host, 8000, timeout=30)
    try:
        connection.request(method, path, body=b"")
        response = connection.getresponse()
        payload = response.read()
        return response.status, json.loads(payload)
    finally:
        connection.close()


def execute(vm, job, root, scene, qwen_case):
    target = root / "many-model"
    samples = scene.get("activation_samples", 1)
    if samples == 1:
        return execute_sample(vm, job, target, scene, qwen_case)
    target.mkdir()
    result = dict(pass_=False, diagnostic=True, samples=[],
                  boundary="Repeated disk activation, cold park and restore in one already booted guest; each sample serves both models through shared HTTP and the same compiled client. Mismatch observations only. Shared device backing remains resident.")
    try:
        for index in range(samples):
            output = target / str(index)
            sample = execute_sample(vm, job, output, scene, qwen_case)
            result["samples"].append(dict(location=str(output / "done.json"),
                                          **sample))
            save(target / "progress.json", result)
        result["pass_"] = True
        return result
    finally:
        save(target / "done.json", result)


def execute_sample(vm, job, target, scene, qwen_case):
    target.mkdir()
    boundary = "shared HTTP owner, real Qwen3-0.6B and Flash IQ3_S Instances, compiled client; completion/count acceptance; reference mismatches are observations"
    result = dict(pass_=False, diagnostic=True, boundary=boundary, runs=[],
                  flash_reference_source=scene["flash_case"].get("reference_source"))

    def start(name, rows):
        trace = target / (name + "-requests.jsonl")
        trace.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
        mapping = {row["model_id"]: dict(url=f"http://{vm.host}:8000/generate", model=row["model_id"]) for row in rows}
        output = target / (name + ".json")
        config = dict(engine="modelos", protocol="sglang", model="Qwen3-0.6B",
                      url=f"http://{vm.host}:8000/generate", replay=str(trace),
                      model_map=mapping, replay_time_scale=1, allow_missing_reference=True,
                      capture_reference=True, diagnostic=True, timeout_ms=scene.get("timeout_ms", 7200000),
                      launcher_manifest=str(vm.run_dir / "launcher.json"),
                      qemu_pids=[vm.pid, *map(int, vm.record["vhost_threads"])],
                      output=str(output), raw_output=str(target / (name + "-observed.jsonl")))
        path = target / (name + "-config.json")
        save(path, config)
        log = (target / (name + ".log")).open("w")
        process = subprocess.Popen([str(job / "loadgen"), str(path)], stdout=log, stderr=subprocess.STDOUT)
        log.close()
        return process, output

    def finish(child, output, count):
        # A long all-CPU expert prefill produces no network token yet. Retain
        # actual Instance Step counts so progress and a stalled Op differ.
        while child.poll() is None:
            status, stats=control(vm,"GET","/modelos/control/stats")
            progress=dict(monotonic_ns=time.monotonic_ns(),status=status,
                          models=stats.get("models",[]),tokens_out=stats.get("tokens_out"),
                          objects=stats.get("objects"),bytes=stats.get("bytes"),
                          free_bytes=stats.get("free_bytes"))
            result["last_progress"]=progress
            with (target/"progress.jsonl").open("a") as stream:
                stream.write(json.dumps(progress,separators=(",",":"))+"\n")
            save(target/"progress.json",result)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Still running: the next poll iteration records progress again.
                pass
        code = child.wait()
        if code:
            raise RuntimeError(f"Compiled client exited {code}: {output}")
        row = json.loads(output.read_text())
        result["runs"].append(dict(location=str(output), complete=row.get("complete"),
                                   output_tokens=row.get("complete_output_tokens"),
                                   mismatch_rate_complete=row.get("mismatch_rate_complete")))
        save(target / "progress.json", result)
        if row.get("complete") != count:
            raise RuntimeError(f"Incomplete shared HTTP requests: {output}")
        return row

    qwen = dict(case_id="qwen-active-128", model_id="qwen3-0.6b", arrival_ns=0,
                input_tokens=128, output_tokens=128, shape="128/128",
                text=qwen_case["text"][0] if isinstance(qwen_case["text"], list) else qwen_case["text"],
                references={"modelos": dict(output_ids=qwen_case["output_ids"], output_text=qwen_case["output_text"])})
    # B1 oracle rows may retain their outer batch dimension.
    reference=qwen["references"]["modelos"]
    if reference["output_ids"] and isinstance(reference["output_ids"][0], list):
        reference["output_ids"]=reference["output_ids"][0]
    if isinstance(reference["output_text"], list): reference["output_text"]=reference["output_text"][0]
    _, before=control(vm,"GET","/modelos/control/stats")
    result["before_activation"] = before
    child, output = start("qwen-during-activation", [qwen])
    children=[child]
    try:
        while True:
            _, active=control(vm,"GET","/modelos/control/stats")
            if active.get("admitted",0)>before.get("admitted",0) or child.poll() is not None:break
            time.sleep(0.001)
        result["qwen_live_at_load"]=active.get("live",0)
        started=time.monotonic_ns()
        status, response = control(vm, "POST", "/modelos/control/load/Qwen3.8-Flash-Next")
        save(target / "load-response.json", dict(status=status, response=response))
        if status not in (200, 202): raise RuntimeError("Flash activation did not start")
        while True:
            status, stats = control(vm, "GET", "/modelos/control/stats")
            flash=next((row for row in stats.get("models", []) if row["id"]=="Qwen3.8-Flash-Next"), {})
            if flash.get("state")=="ready": break
            if flash.get("state")=="failed" or vm.poll() is not None:
                raise RuntimeError("Flash activation failed")
            time.sleep(0.05)
        result["activation_to_ready_ns"]=time.monotonic_ns()-started
        result["after_activation"]=stats
        result["flash_instance"]=flash.get("instance")
        finish(child, output, 1)
        flash=dict(scene["flash_case"], arrival_ns=0)
        flash.setdefault("references", {})
        qwen["case_id"]="qwen-alongside-flash-128"
        qwen["arrival_ns"]=0
        # Both local tokenizer namespaces may allocate ID1; the owner scopes it.
        child, output=start("both-models-128", [flash, qwen]);children.append(child)
        summary=finish(child, output, 2)
        raw=[json.loads(line) for line in (target/"both-models-128-observed.jsonl").read_text().split("\n") if line.strip()]
        first=next(row for row in raw if row["model_id"]==flash["model_id"])
        result["activation_to_first_token_ns"]=int(first["first_token_monotonic_ns"])-started
        # A short second Request uses the same warm Flash Model and fresh reset.
        warm=dict(scene.get("warm_case", dict(flash,shape="2/2",input_tokens=2,output_tokens=2,text="hello world")),
                  case_id="flash-warm-reset",arrival_ns=0,references={})
        warm.pop("reference_source", None)
        child, output=start("flash-warm-reset",[warm]);children.append(child)
        finish(child,output,1)
        if scene.get("cold_park"):
            _, before=control(vm,"GET","/modelos/control/stats")
            park_started=time.monotonic_ns()
            status, response=control(vm,"POST","/modelos/control/park/Qwen3.8-Flash-Next")
            result["park_response"]=dict(status=status,response=response)
            while True:
                _, parked=control(vm,"GET","/modelos/control/stats")
                model=next(row for row in parked["models"] if row["id"]=="Qwen3.8-Flash-Next")
                if model["state"]=="retained":break
                if model["state"]=="failed":raise RuntimeError("Flash cold parking failed")
                time.sleep(0.05)
            result["cold_park"]=dict(before=before,parked=parked,device_scratch_retained=True,
                                     park_to_retained_ns=time.monotonic_ns()-park_started)
            qwen["case_id"]="qwen-during-flash-restore"
            child, output=start("qwen-during-flash-restore",[qwen]);children.append(child)
            restored_start=time.monotonic_ns()
            status,response=control(vm,"POST","/modelos/control/load/Qwen3.8-Flash-Next")
            result["restore_response"]=dict(status=status,response=response)
            while True:
                _, restored=control(vm,"GET","/modelos/control/stats")
                model=next(row for row in restored["models"] if row["id"]=="Qwen3.8-Flash-Next")
                if model["state"]=="ready":break
                if model["state"]=="failed":raise RuntimeError("Flash cold restore failed")
                time.sleep(0.05)
            result["cold_park"].update(restored=restored,restore_to_ready_ns=time.monotonic_ns()-restored_start)
            finish(child,output,1)
            warm["case_id"]="flash-after-cold-restore"
            child, output=start("flash-after-cold-restore",[warm]);children.append(child)
            finish(child,output,1)
            raw=[json.loads(line) for line in (target/"flash-after-cold-restore-observed.jsonl").read_text().split("\n") if line.strip()]
            result["cold_park"]["restore_to_first_token_ns"]=int(raw[0]["first_token_monotonic_ns"])-restored_start
        status, response=control(vm,"POST","/modelos/control/unload/Qwen3.8-Flash-Next")
        result["unload_response"]=dict(status=status,response=response)
        while True:
            _, stats=control(vm,"GET","/modelos/control/stats")
            flash=next((row for row in stats.get("models",[]) if row["id"]=="Qwen3.8-Flash-Next"),{})
            if flash.get("state")=="unloaded":break
            if flash.get("state")=="failed":raise RuntimeError("Flash retirement failed")
            time.sleep(0.05)
        result["after_unload"] = stats
        result["pass_"]=True
        return result
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()
        save(target/"done.json",result)
