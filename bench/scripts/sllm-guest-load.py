#!/usr/bin/env python3
"""ServerlessLLM's store and loader, measured INSIDE the guest (which owns the GPU).

The store creates a CUDA stream at startup, so on the host - where the 5090 is
passed through and invisible - it dies with "CUDA driver version is
insufficient". In the guest it has the device.

Reports, per model: the time to save it into the store (CPU copy), the time for
a cold load into an engine process, and a warm load; GB/s for each. The store's
storage path is on the guest's timing disk when one is mounted at /model, else
/tmp.
"""
import json, os, subprocess, sys, time, signal
from pathlib import Path

VENV = Path("/workspaces/venvs/sllm312")
SRC = Path("/workspaces/sllm-src")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/sllm-guest-load.json")
MODELS = [("qwen3-0.6b", "/local-nvme/models/qwen3-0.6b/hf"),
          ("qwen3-8b", "/local-nvme/models/qwen3-8b-hf")]


def main():
    storage = Path("/model/sllm-store") if Path("/model").is_dir() else Path("/tmp/sllm-store")
    storage.mkdir(parents=True, exist_ok=True)
    result = dict(store=str(storage), models=[], boundary=(
        "ServerlessLLM 0.8.0's own store and loader inside the 32 GiB guest that owns the GPU; load = request "
        "to tensors ready in the engine process, files from the guest's timing disk when /model is mounted."))
    env = dict(os.environ, PYTHONPATH=str(SRC))
    server = subprocess.Popen([str(VENV / "bin/sllm-store"), "start", "--storage-path", str(storage),
                               "--port", "8073", "--mem-pool-size", "2GB"],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True)
    try:
        from sllm_store.client import SllmStoreClient
        from sllm_store.transformers import save_model, load_model
        from transformers import AutoModelForCausalLM
        deadline = time.monotonic() + 180
        client = None
        while time.monotonic() < deadline:
            try:
                client = SllmStoreClient("localhost:8073"); break
            except Exception:
                time.sleep(0.5)
        if client is None:
            raise RuntimeError("store did not start")
        for name, path in MODELS:
            p = Path(path)
            if not p.exists():
                result["models"].append(dict(model=name, skipped="checkpoint missing")); continue
            size_gb = sum(f.stat().st_size for f in p.glob("*.safetensors")) / 1e9
            row = dict(model=name, size_gb=size_gb)
            t0 = time.monotonic()
            module = AutoModelForCausalLM.from_pretrained(path, torch_dtype="bfloat16")
            row["hf_load_s"] = round(time.monotonic() - t0, 3)
            t0 = time.monotonic(); save_model(module, str(storage / name))
            row["save_s"] = round(time.monotonic() - t0, 3)
            del module
            for attempt in ("cold", "warm"):
                t0 = time.monotonic()
                model = load_model(str(storage / name), device_map="cpu", storage_path=str(storage))
                row[f"load_{attempt}_s"] = round(time.monotonic() - t0, 3)
                del model
            row["gb_per_s_warm"] = round(size_gb / row["load_warm_s"], 2) if row.get("load_warm_s") else None
            result["models"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        os.killpg(server.pid, signal.SIGTERM)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
