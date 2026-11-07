"""Native base q/v projections for the retained second-Step LoRA inputs."""

import json
from pathlib import Path
import shutil
import struct
from serve.training import backward, lora_pointwise_native


def prepare(base, compiled, model_input, output):
    from serve.eval.result import source_identity

    base, compiled, output = map(Path, (base, compiled, output))
    source = json.loads((compiled / "lora-pointwise.json").read_text())
    from serve.training.reference import verify

    model_input = Path(model_input)
    pins = verify(dict(manifest=str(model_input)))
    if pins["settings"] != source["settings"]:
        raise ValueError("Changed pinned model/training inputs")
    model = model_input.parent / "model" / "model.safetensors"
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    first = 5 + sum(
        len(manifest[k]["cases"])
        for k in (
            "training_backward",
            "training_optimizer",
            "training_lora_forward",
            "training_lora_pointwise",
        )
    )
    cases = []
    with model.open("rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        if header_size > 64 * 1024 * 1024:
            raise ValueError("Oversized safetensors header")
        header = json.loads(f.read(header_size))
        for i, row in enumerate(source["cases"]):
            adapter = row["adapter"]
            width = 2048 if i % 2 == 0 else 1024
            weight = header[adapter + ".weight"]
            begin, end = weight["data_offsets"]
            if (
                weight["dtype"] != "BF16"
                or weight["shape"] != [width, 1024]
                or end - begin != width * 1024 * 2
            ):
                raise ValueError("Changed pinned base projection weight")
            c = dict(
                slot=first + i,
                adapter=adapter,
                role="base_projection",
                lora_forward=True,
                native_base=True,
                reducing=False,
                shape=[64, width, 1024],
                splits=1,
                prior_slot=0,
                valid_columns=width,
                entry=manifest["wmma"]["entry"],
                cubin=manifest["wmma"]["cubin"],
                grid=[32, width // 128, 1],
                block=[32, 1, 1],
                dynamic_shared=16896,
                buffers={},
                output_payload=dict(offset=128, bytes=64 * width * 2, guard=128, guard_byte=165),
            )
            # Read just this layer's bounded weight extent, never the whole model.
            f.seek(8 + header_size + begin)
            raw = f.read(end - begin)
            if len(raw) != end - begin:
                raise ValueError("Truncated base projection weights")
            x = manifest["training_lora_forward"]["cases"][i * 3]["buffers"]["input"]["file"]
            with (compiled / f"lora-pointwise-{i}-input.bin").open("rb") as inp:
                reference = inp.read(64 * width * 2)
            for name, data in (
                ("weight", raw),
                ("input", (base / x).read_bytes()),
                ("reference", reference),
                ("output", b"\xa5" * (64 * width * 2 + 256)),
            ):
                file = f"lora-base-{first + i}-{name}.bin"
                (output / file).write_bytes(data)
                c["buffers"][name] = dict(
                    file=file,
                    bytes=len(data),
                    kind="reference"
                    if name == "reference"
                    else "output"
                    if name == "output"
                    else "input",
                )
            cases.append(c)
            update = manifest["training_lora_pointwise"]["cases"][i]
            update.update(
                second_prior_slot=first + i,
                second_prior_prefix=0,
                second_prior_bytes=64 * width * 2,
                second_prior_tag="lora-base",
            )
    manifest["training_lora_base"] = dict(
        format="modelos-native-lora-base-v1",
        cases=cases,
        producer_commit=source_identity()["commit"],
        model_source=str(model),
        model_input_manifest=str(model_input),
        model_input_producer_commit=pins["producer_commit"],
        source_base_bundle=str(base.resolve()),
        compiled_source=str(compiled.resolve()),
        reference_producer_commit=source["reference_producer_commit"],
        tolerance=backward.TOLERANCE,
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)
    lora_pointwise_native.validate(output, manifest)


def validate(root, manifest):
    training = manifest.get("training_lora_base")
    if training is None:
        return []
    cases = training["cases"]
    first = 5 + sum(
        len(manifest[k]["cases"])
        for k in (
            "training_backward",
            "training_optimizer",
            "training_lora_forward",
            "training_lora_pointwise",
        )
    )
    if (
        training["format"] != "modelos-native-lora-base-v1"
        or len(cases) != 56
        or training["tolerance"] != backward.TOLERANCE
    ):
        raise ValueError("Changed base projection coverage")
    for i, c in enumerate(cases):
        target = "q" if i % 2 == 0 else "v"
        width = 2048 if i % 2 == 0 else 1024
        if (
            c["slot"] != first + i
            or c["adapter"] != f"model.layers.{i // 2}.self_attn.{target}_proj"
            or c["role"] != "base_projection"
            or not c["native_base"]
            or not c["lora_forward"]
            or c["reducing"]
            or c["prior_slot"]
            or c["splits"] != 1
            or c["shape"] != [64, width, 1024]
            or c["valid_columns"] != width
            or c["grid"] != [32, width // 128, 1]
            or c["block"] != [32, 1, 1]
            or c["dynamic_shared"] != 16896
            or c["entry"] != manifest["wmma"]["entry"]
            or c["cubin"] != manifest["wmma"]["cubin"]
            or c["output_payload"]
            != dict(offset=128, bytes=64 * width * 2, guard=128, guard_byte=165)
        ):
            raise ValueError("Changed base projection geometry")
        for name, size in dict(
            input=64 * 1024 * 2,
            weight=width * 1024 * 2,
            reference=64 * width * 2,
            output=64 * width * 2 + 256,
        ).items():
            item = c["buffers"][name]
            path = Path(root) / item["file"]
            if (
                Path(item["file"]).name != item["file"]
                or path.is_symlink()
                or item["bytes"] != size
                or path.stat().st_size != size
            ):
                raise ValueError("Changed base projection input extent")
    return cases


def emit_header(root, manifest, lines):
    return backward.emit_header(
        root, manifest, lines, cases=validate(root, manifest), include_reduction=False
    )


def cuda(root, manifest, api, fixtures):
    results = {}
    for c in validate(root, manifest):
        tag = f"lora-base-{c['slot']}"
        r = fixtures.cuda_component(
            root,
            c,
            api,
            lambda pointers: [fixtures.wmma_arguments(c["shape"], pointers, splits=1)],
            tag,
            compare_reference=lambda actual, expected: backward.metrics(actual, expected, c),
        )
        results[str(c["slot"])] = dict(r, output=str(Path(root) / f"cuda-{tag}-output.bin"))
    return dict(pass_=True, count=len(results), cases=results)


def compare(root, manifest, oracle, directory):
    r = backward.compare(
        root,
        manifest,
        oracle,
        directory,
        cases=validate(root, manifest),
        retirement="M7_LORA_BASE_RETIRED",
        kind=0,
    )
    r["boundary"] = (
        "native q/v base projections on retained second-Step inputs; not integrated transformer training"
    )
    return r
