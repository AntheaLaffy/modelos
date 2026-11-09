"""Plan-shaped benchmark adapter; all guests use guest.py and the job runner."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
from serve.eval.guest import launch, client_affinity, vendor, STOP
from serve.eval.result import save
from serve.eval.artifacts import verify
from serve.eval.process import stop_group, own_descendants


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
    with opener.open(base + "/v1/models", timeout=2) as reply:
        model = json.load(reply)["data"][0]["id"]
    if not isinstance(model, str) or not model:
        raise ValueError("Missing baseline model identity")
    return model


def execute(job, inputs):
    """Take the GPU lock outside the disposable benchmark child, as for gates."""
    config = inputs.get("perf") or inputs["lifecycle"]
    verify(config)
    if config.get("cold_start"):
        from serve.eval.cold import execute as cold_start
        return cold_start(job, inputs)
    if config["engine"] != "modelos" and not config.get("payload"):
        import shutil
        from serve.eval.stock import prepare, payload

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
            if not config.get("disk"):
                raise ValueError("Specify the accepted baseline local raw disk")
            shutil.copyfile(script, job / "guest.sh")
        mode=config.get("lifecycle",{})
        configured_mount=mode.get("disk_mount")
        mount=(Path(configured_mount) if isinstance(configured_mount,str) else job/"lifecycle/model") if configured_mount else None
        if mount:mount.mkdir(parents=True,exist_ok=True)
        data_mounts=config.get("data_disks",[])
        for disk in data_mounts:Path(disk["mount"]).mkdir(parents=True,exist_ok=True)
        prepare(job,disk_mount=mount,data_mounts=data_mounts,switch_root=any(model.get("checkpoint") for model in mode.get("models",[])))
        save(job / "perf-prepared.json", dict(payload=payload(job)))
    command = [
        "flock",
        "--no-fork",
        str(paths["gpu_lock"]),
        sys.executable,
        str(Path(__file__).resolve()),
        str(job),
    ]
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
                env=dict(os.environ, MODELOS_GATE_LIBRARY=str(job / "libmodelos_gate.so")),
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
                from serve.eval.cold import sample_files
                result["cold_files"] = sample_files(cfg, payload, disk)
            with launch(
                payload,
                job / "guest",
                profile=cfg.get("profile", "small"),
                timing_disk=disk,
                lock_held=True,
                firmware_disk=disk if modelos else None,
                nvme=modelos,
                data_disks=[disk["path"] for disk in cfg.get("data_disks",[])],
            ) as vm:
                base = f"http://{vm.host}:{cfg.get("port",8000)}"
                deadline = time.monotonic() + 600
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
                        model = served_model(base, cfg)
                        break
                    except (OSError, ValueError, KeyError, IndexError, TypeError):
                        if vm.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(
                                "Perf HTTP readiness failed; see guest/eval-boot.log"
                            )
                        time.sleep(0.2)
                vm.verify()
                save(
                    job / "client-start.json",
                    dict(
                        base=base,
                        served_model=model,
                        qemu_pids=[vm.pid, *map(int, vm.record["vhost_threads"])],
                        launcher=str(vm.run_dir / "launcher.json"),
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
                    from serve.eval.cold import phases
                    result["cold_start"]["cold_files"] = result["cold_files"]
                    result["cold_start"]["phases"] = phases((vm.run_dir / "eval-boot.log").read_text(errors="replace"))
    except BaseException as error:
        result["error"] = repr(error)
    finally:
        if child is not None:
            stop_group(child)
        result["vendor_after"] = hex(vendor())
        if result["vendor_after"] == "0xffff":
            STOP.write_text("ModelOS real vendor ffff; last guest " + str(job) + "\n")
        save(job / "perf-done.json", result)
    return 0 if result["pass_"] else 1


if __name__ == "__main__":
    # The public entry point is ./modelos test perf; this is its flock child.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(guest(Path(sys.argv[1])))
