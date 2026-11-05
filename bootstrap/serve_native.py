"""Start the built kernel-only text service and require its first exact HTTP answer."""

import importlib.util
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/workspaces")


def answer(host, oracle):
    body = json.dumps(
        dict(
            text=oracle["prompt"],
            sampling_params=dict(max_new_tokens=oracle["outputs"], temperature=0, ignore_eos=True),
            stream=True,
        )
    ).encode()
    request = urllib.request.Request(
        "http://" + host + ":8000/generate", data=body, headers={"Content-Type": "application/json"}
    )
    final = None
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 200:
            raise RuntimeError("HTTP status " + str(response.status))
        for line in response:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            final = json.loads(line[6:])
    if (
        not final
        or final.get("output_ids") != oracle["output_ids"]
        or not final.get("text", "").strip()
    ):
        raise RuntimeError(
            "First HTTP answer did not pass the original-worker token/nonempty-text gate"
        )
    return final


def main():
    config_path = WORK / "bootstrap-inputs.json"
    image = WORK / "serve/bootstrap-image"
    required = [
        config_path,
        image / "binding.json",
        image / "bzImage",
        image / "memory.bin",
        WORK / "serve/bootstrap-oracle.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Missing built inputs; run modelos bootstrap --gpu first:\n  " + "\n  ".join(missing)
        )
    config = json.loads(config_path.read_text())
    binding = json.loads((image / "binding.json").read_text())
    if not binding.get("native_text_gateway"):
        raise SystemExit(
            "Image has no native HTTP/tokenizer runtime; build with MODELOS_TEXT_RUNTIME"
        )
    loader = ROOT / "serve/eval/guest.py"
    spec = importlib.util.spec_from_file_location("modelos_bootstrap_launcher", loader)
    guest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guest)
    guest.DEVICES = tuple(config["devices"])

    def vendor():
        with (Path("/sys/bus/pci/devices") / config["devices"][0] / "config").open(
            "rb", buffering=0
        ) as source:
            return int.from_bytes(source.read(2), "little")

    guest.vendor = vendor
    # A first-answer diagnostic needs no model timing disk. Keep the launcher's
    # exact raw/cache=none policy on a local file; do not call this final data.
    disk = Path("/var/tmp/modelos-disk-tier/bootstrap.raw")
    disk.parent.mkdir(parents=True, exist_ok=True)
    if not disk.exists():
        with disk.open("wb") as output:
            output.truncate(64 << 20)
    run = WORK / "serve" / time.strftime("bootstrap-http-%Y%m%dT%H%M%SZ", time.gmtime())
    command = [
        "qemu-system-x86_64",
        "-kernel",
        str(image / "bzImage"),
        "-append",
        "console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off "
        + f"memmap={binding['reserved_bytes'] // 1024}K$0x100000000 "
        + f"memmap={(binding['text_asset_bytes'] + 4095) // 4096 * 4}K$0x{binding['text_asset_phys']:x}",
        "-device",
        f"loader,file={image}/memory.bin,addr={binding['data_phys']},force-raw=on",
        "-device",
        f"loader,file={binding['text_asset']},addr={binding['text_asset_phys']},force-raw=on",
    ]
    with guest.launch(command, run, profile="small", timing_disk=disk) as vm:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if vm.poll() is not None:
                raise RuntimeError("Native guest exited; inspect " + str(run / "eval-boot.log"))
            log = (run / "eval-boot.log").read_text(errors="replace")
            if "SERVE_READY port=7373" in log and "TEXT_GATEWAY_READY port=8000" in log:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError(
                "Native HTTP readiness timeout; inspect " + str(run / "eval-boot.log")
            )
        if "L1_RM_CONTEXT cpl=0 mm=none" not in log or "MODEL_OBJECTS ready=1 rust=1" not in log:
            raise RuntimeError("Native CPL0/Rust object gates missing; no first-answer claim")
        vm.verify()
        oracle = json.loads((WORK / "serve/bootstrap-oracle.json").read_text())
        with vm.client_affinity():
            result = answer(vm.host, oracle)
        receipt = dict(
            pass_=True,
            boundary="native kernel HTTP/SSE text in/out, tokenizer/detokenizer in guest; original-worker exact IDs; first-answer diagnostic, not a final evaluation",
            answer=result,
            endpoint="http://" + vm.host + ":8000/generate",
            launcher=str(run / "launcher.json"),
            source=json.loads((ROOT / "BOOTSTRAP-SOURCE.json").read_text()),
        )
        (WORK / "serve/http-ready.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("MODELOS_HTTP_READY " + json.dumps(receipt), flush=True)
        print(
            "Native server remains running; Ctrl-C tears down QEMU/tap and releases the GPU lock.",
            flush=True,
        )
        vm.wait()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit("MODELOS_SERVE_FAILED: " + str(error))
