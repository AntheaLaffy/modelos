#!/usr/bin/env python3
"""ServerlessLLM's own load and switch times on this machine.

Starts its store server, saves Qwen3-0.6B (and optionally Qwen3-8B) into the
store, then times loading a model into an engine process, twice: cold (first
load) and warm (a second load after the store's pages are resident). Writes a
JSON record that `bench run` turns into a results line.

This replaces the 3.5 GB/s paper rate in experiments/headline-sim with a number
measured on this box.
"""
import json, os, subprocess, sys, time, signal
from pathlib import Path

VENV = Path("/workspaces/venvs/sllm312")
SRC = Path("/workspaces/sllm-src")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/sllm-load.json")
MODELS = [("qwen3-0.6b", "/local-nvme/models/qwen3-0.6b/hf"),
          ("qwen3-8b", "/local-nvme/models/qwen3-8b-hf")]
STORAGE = Path("/local-nvme/models/sllm-store")


def main():
    STORAGE.mkdir(parents=True, exist_ok=True)
    result = dict(store=str(STORAGE), models=[], boundary=(
        "ServerlessLLM's own store and loader in its py3.12 venv; load = the time from the request to the "
        "model's tensors being ready in the engine process, on this host's NVMe. No GPU is visible to the host "
        "(the GPU belongs to the guest), so this is the host-side load path."))
    env = dict(os.environ, PYTHONPATH=str(SRC), SLLM_STORE_STORAGE_PATH=str(STORAGE))
    server = subprocess.Popen([str(VENV / "bin/sllm-store"), "start", "--storage-path", str(STORAGE),
                               "--port", "8073"], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        # Wait for the store's ping socket.
        from sllm_store.client import SllmStoreClient
        deadline = time.monotonic() + 120
        client = None
        while time.monotonic() < deadline:
            try:
                client = SllmStoreClient("localhost:8073"); break
            except Exception:
                time.sleep(0.5)
        if client is None:
            raise RuntimeError("store did not start")
        from sllm_store.transformers import save_model, load_model
        from transformers import AutoModelForCausalLM
        for name, path in MODELS:
            row = dict(model=name, size_gb=sum(f.stat().st_size for f in Path(path).glob("*.safetensors")) / 1e9
                       if Path(path).exists() else None)
            if row["size_gb"] is None:
                result["models"].append(dict(row, skipped="checkpoint missing")); continue
            # save_model takes the module and the store directory it writes to;
            # load_model reads it back by that path. The store server must be
            # running for the client side of save/load.
            t0 = time.monotonic()
            module = AutoModelForCausalLM.from_pretrained(path, torch_dtype="bfloat16")
            row["hf_load_s"] = time.monotonic() - t0
            t0 = time.monotonic(); save_model(module, str(STORAGE / name)); row["save_s"] = time.monotonic() - t0
            del module
            for attempt in ("cold", "warm"):
                t0 = time.monotonic()
                model = load_model(str(STORAGE / name), device_map="cpu", storage_path=str(STORAGE))
                row[f"load_{attempt}_s"] = time.monotonic() - t0
                del model
            row["gb_per_s_warm"] = row["size_gb"] / row["load_warm_s"] if row.get("load_warm_s") else None
            result["models"].append(row)
    finally:
        os.killpg(server.pid, signal.SIGTERM)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
