# SPDX-License-Identifier: MIT
"""Native-kernel checks called only by the unified GPU suite controller."""

import fcntl
import importlib
import json
from pathlib import Path
import re
import shutil
import shlex
import time

from serve.eval.artifacts import tree_digest
from serve.eval.guest import launch
from serve.eval.result import save
from serve.eval import stock


def fixture_module():
    return importlib.import_module("serve.gpu-native.fixtures")


def freeze(config, storage):
    source = Path(config["bundle"]).resolve()
    pin = config["sha256"]
    if not source.is_dir() or tree_digest(source) != pin:
        raise ValueError("Missing or changed native fixture bundle")
    fixture_module().validate(source)
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Native fixture bundle must contain regular immutable inputs")
    target = storage / "native-input"
    shutil.copytree(source, target)
    if tree_digest(target) != pin:
        raise ValueError("Native fixture changed during submission snapshot")
    return dict(bundle=str(target), sha256=pin)


def oracle(job, config):
    """Acquire the stock-CUDA bytes, with a short hold on the existing GPU lock."""
    source = Path(config["bundle"])
    if tree_digest(source) != config["sha256"]:
        raise ValueError("Frozen native fixture changed")
    root = job / "native-cuda"
    root.mkdir()
    data = root / "data"
    shutil.copytree(source, data)
    script = Path(__file__).with_name("fixtures.py")
    # This is the accepted stock OS payload. No baseline CPU/RAM/NIC setup is
    # selected here; the shared launcher applies the existing small profile.
    (root / "guest.sh").write_text(
        "set -eu\nexport LD_LIBRARY_PATH=/usr/lib\n"
        + shlex.join(["/usr/bin/python3", str(script), "cuda-oracle", str(data)])
        + "\n"
    )
    stock.prepare(root)
    try:
        with Path("/workspaces/gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with launch(stock.payload(root), root, profile="small", lock_held=True) as vm:
                deadline = time.monotonic() + 90
                while True:
                    log = (root / "eval-boot.log").read_text(errors="replace")
                    if "PERF_JOB_EXIT=0" in log:
                        break
                    if vm.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Native CUDA oracle failed: " + log[-3000:])
                    time.sleep(0.05)
        result = json.loads((data / "cuda-oracle.json").read_text())
        if not result["pass_"] or not result["guards_exact"]:
            raise AssertionError("CUDA oracle did not pass")
        if fixture_module().digest(data / "cuda-output.bin") != result["output_sha256"]:
            raise AssertionError("CUDA output changed")
        if "wmma" in result:
            w = result["wmma"]
            if not w["pass_"] or not w["guards_exact"] or not w["cpu_exact"]:
                raise AssertionError("WMMA CUDA/CPU oracle did not pass")
            if fixture_module().digest(data / "cuda-wmma-output.bin") != w["output_sha256"]:
                raise AssertionError("CUDA WMMA output changed")
            w["output"] = str(data / "cuda-wmma-output.bin")
        result["output"] = str(data / "cuda-output.bin")
        result["fixture"] = str(data / "fixture.json")
        save(root / "done.json", result)
        # The stock input is reproducible; keep the actual console/bytes and
        # shared-launcher record, not another compressed driver copy.
        (root / "init.cpio.gz").unlink(missing_ok=True)
        shutil.rmtree(root / "init-root")
        return result
    except Exception as error:
        failure = dict(pass_=False, error=repr(error), boundary="stock CUDA kernel oracle")
        from serve.eval.guest import vendor, STOP

        if vendor() == 0xFFFF:
            STOP.write_text("Real vendor ffff after native oracle; last guest " + str(root) + "\n")
        else:
            from serve.eval.health import health, HealthSetupError

            try:
                failure["health"] = health(job)
            except HealthSetupError as setup:
                failure["health_not_run"] = str(setup)
            except Exception as fault:
                failure["health_error"] = repr(fault)
                STOP.write_text(
                    "Stock CUDA health failed after native oracle; last guest " + str(root) + "\n"
                )
        save(root / "done.json", failure)
        raise


def collect(vm):
    """Read immutable, fenced receipt bytes after requests/idle accounting.

    The compute outputs, mappings and channel have already retired. Only the
    small CPU receipt objects remain. QMP reads RAM without suspending a GPU
    holder or changing any VM/device setup; no hashes replace byte comparison.
    """
    log = (vm.run_dir / "eval-boot.log").read_text(errors="replace")
    records = re.findall(
        r"M6_NATIVE_RESULT kind=(\d+) physical=([0-9a-f]+) bytes=(\d+) retained_ram=1", log
    )
    if not records:
        return None  # historical serial-byte fixtures remain readable
    outputs = {}
    for kind, physical, size in records:
        kind, physical, size = int(kind), int(physical, 16), int(size)
        if (
            kind not in (1, 2)
            or str(kind) in outputs
            or not 0 < size <= 65536
            or physical < 0x100000
            or physical + size > 0x40000000
        ):
            raise AssertionError("Invalid or duplicate native receipt RAM range")
        path = vm.run_dir / f"native-output-{kind}.bin"
        if path.exists():
            raise AssertionError("Native output receipt already exists")
        reply = vm.qmp(
            "human-monitor-command",
            {"command-line": f"pmemsave 0x{physical:x} {size} {json.dumps(str(path))}"},
        )
        if reply or not path.is_file() or path.stat().st_size != size:
            raise AssertionError("Incomplete native RAM output receipt")
        outputs[str(kind)] = dict(
            file=path.name, physical=physical, bytes=size, sha256=fixture_module().digest(path)
        )
    save(
        vm.run_dir / "native-output.json",
        dict(
            format_version=1,
            outputs=outputs,
            boundary="Post-request QMP read of immutable CPU receipt objects; full bytes retained",
        ),
    )
    return outputs


def compare_bytes(log, manifest, oracle_result, tag, bytes_tag, output_dir=None):
    """One required case, with separate byte/release identity and no omissions."""
    begin = re.findall(tag + r"_BEGIN bytes=(\d+) cubin=([0-9a-f]{64})", log)
    expected_size = manifest["buffers"]["output"]["bytes"]
    if (
        len(begin) != 1
        or int(begin[0][0]) != expected_size
        or begin[0][1] != manifest["cubin_sha256"]
    ):
        raise AssertionError("Native case identity or output extent differs: " + tag)
    if "M6_NATIVE_RESULT " in log:
        if output_dir is None:
            raise AssertionError("Native RAM output receipt directory missing")
        kind = 2 if tag == "M6_NATIVE_WMMA" else 1
        descriptors = re.findall(
            rf"M6_NATIVE_RESULT kind={kind} physical=([0-9a-f]+) bytes=(\d+) retained_ram=1", log
        )
        receipt = json.loads((Path(output_dir) / "native-output.json").read_text())
        if receipt.get("format_version") != 1:
            raise AssertionError("Unsupported native RAM receipt")
        record = receipt["outputs"][str(kind)]
        if (
            len(descriptors) != 1
            or int(descriptors[0][0], 16) != record["physical"]
            or int(descriptors[0][1]) != expected_size
            or record["bytes"] != expected_size
            or record["file"] != f"native-output-{kind}.bin"
        ):
            raise AssertionError("Native RAM output identity differs")
        path = Path(output_dir) / record["file"]
        if fixture_module().digest(path) != record["sha256"]:
            raise AssertionError("Native RAM output receipt changed")
        output = path.read_bytes()
        if len(output) != expected_size:
            raise AssertionError("Native RAM output extent differs")
    else:
        output = bytearray(expected_size)
        seen = bytearray(expected_size)
        for offset, hexdata in re.findall(bytes_tag + r" offset=(\d+) hex=([0-9a-f]+)", log):
            at, chunk = int(offset), bytes.fromhex(hexdata)
            end = at + len(chunk)
            if not chunk or end > expected_size or any(seen[at:end]):
                raise AssertionError("Native output overlaps or exceeds its extent")
            output[at:end], seen[at:end] = chunk, b"\x01" * len(chunk)
        if not all(seen):
            raise AssertionError("Native output bytes are missing: " + tag)
    end = re.findall(tag + r"_END release=(\d+) expected=(\d+)", log)
    if len(end) != 1 or not int(end[0][0]) or end[0][0] != end[0][1]:
        raise AssertionError("Native GPU release is incomplete: " + tag)
    p = manifest["output_payload"]
    lo, hi = p["offset"], p["offset"] + p["bytes"]
    sentinel = bytes([p["guard_byte"]])
    if output[:lo] != sentinel * lo or output[hi:] != sentinel * (len(output) - hi):
        raise AssertionError("Native output guard differs: " + tag)
    expected = Path(oracle_result["output"]).read_bytes()
    if len(expected) != p["bytes"] or output[lo:hi] != expected:
        raise AssertionError("Native bytes differ from the same cubin under CUDA: " + tag)
    return dict(
        pass_=True,
        status="passed",
        exact_bytes=p["bytes"],
        guards_exact=True,
        grid=manifest["grid"],
        boundary="native GPU vs identical production cubin on stock CUDA",
    )


def compare(log, config, oracle_result, output_dir=None):
    """Every case present in the immutable build input must pass exactly."""
    manifest = fixture_module().validate(Path(config["bundle"]))
    m = re.search(r"M6_NATIVE_AFFINE_PASS words=(\d+) matched=(\d+) guards=1 release=(\d+)", log)
    if not m or int(m[1]) != 1739 or int(m[2]) != 1739 or not int(m[3]):
        raise AssertionError("Native affine exact-output/release gate missing")
    result = compare_bytes(
        log, manifest, oracle_result, "M6_NATIVE_STAGE2", "M6_NATIVE_BYTES", output_dir
    )
    if "wmma" in manifest:
        expected = oracle_result["wmma"]
        if not expected.get("cpu_exact"):
            raise AssertionError("WMMA independent CPU oracle missing")
        result["wmma"] = compare_bytes(
            log, manifest["wmma"], expected, "M6_NATIVE_WMMA", "M6_NATIVE_WMMA_BYTES", output_dir
        )
        result["wmma"]["shape"] = manifest["wmma"]["shape"]
        result["wmma"]["cpu_exact"] = True
    return result
