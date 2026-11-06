"""Plan-v2 production commands; the shared launcher alone owns guest setup."""

from pathlib import Path


def command(engine, model, cache, source, batch=1, prefill_graph=False, workload="closed"):
    cache = Path(cache)
    source = Path(source)
    env = dict(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_NO_USAGE_STATS="1",
        HOME=str(cache / "home"),
        TMPDIR=str(cache / "tmp"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )
    if engine.startswith("sglang"):
        python = "/workspaces/venvs/perf-sglang/bin/python"
        argv = [
            python,
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(model),
            "--served-model-name",
            "perf",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.85",
            "--max-running-requests",
            "128",
            "--chunked-prefill-size",
            "8192",
            "--cuda-graph-max-bs-decode",
            "64",
            "--enable-tokenizer-batch-encode",
        ]
        if engine == "sglang-best":
            high = batch >= 32 or workload == "open"
            env.update(
                ENGINE_MM="triton-b16-exhaustive-kv8" if high else "triton-b16-exhaustive",
                ENGINE_ROW_WARP="1",
                ENGINE_PREFILL_GATE="" if high else "1",
                ENGINE_WARP_B4="o",
                ENGINE_QKV_WARP="1",
                ENGINE_QK_STOCK_FMA="1",
                ENGINE_QK_HEADER=str(source / "qknorm_rope_stock_fma.cuh"),
                PYTHONPATH=str(source) + ":/workspaces/engine/vendor/cutedsl",
            )
            argv += ["--attention-backend", "triton"]
            if not high:
                argv += ["--triton-attention-num-kv-splits", "2"]
        if prefill_graph:
            argv += ["--cuda-graph-backend-prefill", "breakable"]
    elif engine == "vllm":
        python = "/workspaces/venvs/perf-vllm/bin/python"
        env["VLLM_SERVER_DEV_MODE"] = "1"
        argv = [
            python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(model),
            "--served-model-name",
            "perf",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "128",
            "--gpu-memory-utilization",
            "0.85",
            "--max-num-batched-tokens",
            "8192",
        ]
    elif engine == "trtllm":
        python = "/workspaces/venvs/perf-trtllm/bin/python"
        argv = [
            "/workspaces/venvs/perf-trtllm/bin/trtllm-serve",
            str(model),
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--backend",
            "pytorch",
            "--max_batch_size",
            "128",
            "--max_num_tokens",
            "8192",
            "--max_seq_len",
            "8192",
            "--free_gpu_memory_fraction",
            "0.85",
            "--enable_chunked_prefill",
            "--extra_llm_api_options",
            str(cache / "trt-options.yaml"),
        ]
        env.update(
            OMPI_ALLOW_RUN_AS_ROOT="1",
            OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
            PRTE_ALLOW_RUN_AS_ROOT="1",
            PRTE_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        )
    else:
        raise ValueError(engine)
    venv = Path(python).parents[1]
    libs = f"{venv}/lib/python3.12/site-packages"
    env.update(
        CUDA_HOME="/workspaces/build/perf/cuda/nvidia/cu13",
        PATH=f"/workspaces/build/perf/cuda/nvidia/cu13/bin:{venv}/bin:/usr/bin:/bin",
        LD_LIBRARY_PATH=f"{libs}/nvidia/cu13/lib:{libs}/torch/lib:/usr/lib",
    )
    if engine == "trtllm":
        env["LD_LIBRARY_PATH"] = (
            f"/workspaces/build/perf/mpi/usr/lib/x86_64-linux-gnu:{libs}/tensorrt_libs:{libs}/tensorrt_llm/libs:{libs}/nvidia/nccl/lib:{libs}/nvidia/nvshmem/lib:"
            + env["LD_LIBRARY_PATH"]
        )
    return argv, env
