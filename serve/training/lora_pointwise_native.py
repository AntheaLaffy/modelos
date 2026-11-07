"""Native LoRA scale/add with the actual preceding WMMA delta as an operand."""

import json
from pathlib import Path
import shutil
from serve.training import backward, optimizer_native

ELEMENTS = 131072


def prepare(base, compiled, output):
    from serve.eval.result import source_identity

    base, compiled, output = map(Path, (base, compiled, output))
    source = json.loads((compiled / "lora-pointwise.json").read_text())
    done = json.loads((compiled / "done.json").read_text())
    if (
        not done["pass_"]
        or done["cases"] != 56
        or len(source["cases"]) != 56
        or source["format"] != "modelos-lora-pointwise-v1"
        or source["tolerance"] != backward.TOLERANCE
    ):
        raise ValueError("Require accepted stock LoRA scale/add")
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    first = 5 + sum(
        len(manifest[k]["cases"])
        for k in ("training_backward", "training_optimizer", "training_lora_forward")
    )
    kernel = source["kernel"]
    shutil.copyfile(compiled / kernel["cubin"], output / kernel["cubin"])
    cases = []
    for row in source["cases"]:
        i = row["index"]
        if not row["pass_"]:
            raise ValueError("Unqualified stock projection")
        c = dict(
            row,
            **kernel,
            slot=first + i,
            stage="lora",
            native_kind=9,
            prior_slot=row["prior_matrix_slot"],
            prior_tag="lora-forward",
            prior_prefix=ELEMENTS * 2,
            prior_bytes=row["valid_elements"] * 2,
            shape=[1, ELEMENTS],
            valid_columns=row["valid_elements"],
            role="scale_add",
        )
        buffers = {}
        for name in ("input", "reference"):
            file = f"lora-pointwise-{i}-{name}.bin"
            shutil.copyfile(compiled / file, output / file)
            buffers[name] = dict(
                file=file,
                bytes=(output / file).stat().st_size,
                kind="input" if name == "input" else "reference",
            )
        file = f"lora-pointwise-{i}-output.bin"
        (output / file).write_bytes(b"\xa5" * (ELEMENTS * 2 + 256))
        buffers["output"] = dict(file=file, bytes=ELEMENTS * 2 + 256, kind="output")
        c.update(
            buffers=buffers,
            output_payload=dict(offset=128, bytes=ELEMENTS * 2, guard=128, guard_byte=165),
        )
        cases.append(c)
    manifest["training_lora_pointwise"] = dict(
        format="modelos-native-lora-pointwise-v1",
        cases=cases,
        tolerance=backward.TOLERANCE,
        producer_commit=source_identity()["commit"],
        source_base_bundle=str(base.resolve()),
        compiled_source=str(compiled.resolve()),
        compiled_producer_commit=source["producer_commit"],
        reference_producer_commit=source["reference_producer_commit"],
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)


def validate(root, manifest):
    training = manifest.get("training_lora_pointwise")
    if training is None:
        return []
    cases = training["cases"]
    first = 5 + sum(
        len(manifest[k]["cases"])
        for k in ("training_backward", "training_optimizer", "training_lora_forward")
    )
    if (
        training["format"] != "modelos-native-lora-pointwise-v1"
        or len(cases) != 56
        or training["tolerance"] != backward.TOLERANCE
    ):
        raise ValueError("Changed native LoRA scale/add coverage")
    for i, c in enumerate(cases):
        target = "q" if i % 2 == 0 else "v"
        valid = 64 * (2048 if target == "q" else 1024)
        prior = manifest["training_lora_forward"]["cases"][i * 3 + 2]
        if (
            c["index"] != i
            or c["slot"] != first + i
            or c["native_kind"] != 9
            or c["adapter"] != f"model.layers.{i // 2}.self_attn.{target}_proj"
            or prior["adapter"] != c["adapter"]
            or c["prior_slot"] != prior["slot"]
            or prior["output_payload"]["bytes"] != valid * 2
            or c["prior_prefix"] != ELEMENTS * 2
            or c["prior_bytes"] != valid * 2
            or c["prior_tag"] != "lora-forward"
            or c["valid_columns"] != valid
            or c["shape"] != [1, ELEMENTS]
            or c["stage"] != "lora"
            or c["cubin"] != "optimizer-lora.cubin"
            or c["grid"] != [128, 1, 1]
            or c["block"] != [128, 1, 1]
            or c["dynamic_shared"] != 0
            or c["output_bytes"] != ELEMENTS * 2
            or c["output_payload"]
            != dict(offset=128, bytes=ELEMENTS * 2, guard=128, guard_byte=165)
        ):
            raise ValueError("Changed native LoRA scale/add geometry/causality")
        base_cases = manifest.get("training_lora_base", {}).get("cases", [])
        if base_cases:
            base = base_cases[i]
            if (
                base["adapter"] != c["adapter"]
                or c.get("second_prior_slot") != base["slot"]
                or c.get("second_prior_prefix") != 0
                or c.get("second_prior_bytes") != valid * 2
                or c.get("second_prior_tag") != "lora-base"
            ):
                raise ValueError("Changed native base projection causal connection")
        elif c.get("second_prior_slot", 0):
            raise ValueError("Foreign native base projection operand")
        if c["parameters"] != [
            dict(buffer="input", add=0, bytes=8),
            dict(buffer="output", add=128, bytes=8),
            dict(i32=ELEMENTS, bytes=4),
            dict(u64=0, bytes=8),
            dict(u64=0, bytes=8),
        ]:
            raise ValueError("Changed native LoRA scale/add semantic ABI")
        if optimizer_native.parameter_sizes(Path(root) / c["cubin"], c["entry"]) != [8, 8, 4, 8, 8]:
            raise ValueError("Changed native LoRA scale/add cubin ABI")
        for name, size in dict(
            input=ELEMENTS * 8, reference=ELEMENTS * 2, output=ELEMENTS * 2 + 256
        ).items():
            item = c["buffers"][name]
            path = Path(root) / item["file"]
            if (
                Path(item["file"]).name != item["file"]
                or path.is_symlink()
                or item["bytes"] != size
                or path.stat().st_size != size
            ):
                raise ValueError("Changed native LoRA scale/add input extent")
    return cases


def cuda(root, manifest, api, fixtures):
    return optimizer_native.cuda(
        root,
        manifest,
        api,
        fixtures,
        cases=validate(root, manifest),
        tag_prefix="lora-pointwise",
        compare_reference=backward.metrics,
    )


def emit_header(root, manifest, lines):
    return optimizer_native.emit_header(root, manifest, lines, cases=validate(root, manifest))


def compare(root, manifest, oracle, directory):
    result = backward.compare(
        root,
        manifest,
        oracle,
        directory,
        cases=validate(root, manifest),
        retirement="M7_LORA_POINTWISE_RETIRED",
        kind=0,
    )
    result["boundary"] = (
        "native LoRA scale/add with actual native delta; base projection retained from stock; not integrated training"
    )
    if manifest.get("training_lora_base"):
        result["boundary"] = (
            "native LoRA base+delta projections and scale/add on retained x; not integrated transformer training"
        )
    return result
