"""Native in-place LoRA slice updates on the shared fixture channel."""

import json
from pathlib import Path
import shutil
from serve.training import backward, optimizer_native

PAYLOAD = 64 * 4096 * 2


def prepare(base, compiled, output):
    from serve.eval.result import source_identity

    base, compiled, output = map(Path, (base, compiled, output))
    source = json.loads((compiled / "strided.json").read_text())
    done = json.loads((compiled / "done.json").read_text())
    if (
        source["format"] != "modelos-lora-strided-v1"
        or source["tolerance"] != backward.TOLERANCE
        or not done["pass_"]
        or done["cases"] != 56
    ):
        raise ValueError("Require accepted stock in-place LoRA updates")
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    first = 5 + sum(
        len(manifest[k]["cases"])
        for k in (
            "training_backward",
            "training_optimizer",
            "training_lora_forward",
            "training_lora_pointwise",
            "training_lora_base",
        )
    )
    for kernel in source["kernels"].values():
        shutil.copyfile(compiled / kernel["cubin"], output / kernel["cubin"])
    cases = []
    for row in source["cases"]:
        if not row["pass_"] or not row["untouched_columns_exact"]:
            raise ValueError("Unqualified strided input")
        i = row["index"]
        target = row["target"]
        kernel = source["kernels"][target]
        args = [
            dict(p, buffer="input", add=128) if p.get("buffer") == "qkv" else dict(p)
            for p in kernel["parameters"]
        ]
        c = dict(
            row,
            **kernel,
            slot=first + i,
            shape=[64, 4096],
            valid_columns=4096,
            role="strided_" + target,
            adapter=f"model.layers.{i // 2}.self_attn.{target}_proj",
            prior_slot=first + i - 1 if target == "v" else 0,
            prior_prefix=128 if target == "v" else 0,
            prior_bytes=PAYLOAD if target == "v" else 0,
            prior_tag="lora-strided",
            output_payload=dict(offset=128, bytes=PAYLOAD, guard=128, guard_byte=165),
            buffers={},
        )
        c["parameters"] = args
        for name, src in (("input", "qkv"), ("delta", "delta"), ("reference", "reference")):
            raw = (compiled / f"strided-{i}-{src}.bin").read_bytes()
            if name == "input":
                raw = b"\xa5" * 128 + raw + b"\xa5" * 128
            file = f"lora-strided-{i}-{name}.bin"
            (output / file).write_bytes(raw)
            c["buffers"][name] = dict(
                file=file, bytes=len(raw), kind="reference" if name == "reference" else "input"
            )
        file = f"lora-strided-{i}-output.bin"
        (output / file).write_bytes(b"\xa5" * (PAYLOAD + 256))
        c["buffers"]["output"] = dict(file=file, bytes=PAYLOAD + 256, kind="output")
        cases.append(c)
    manifest["training_lora_strided"] = dict(
        format="modelos-native-lora-strided-v1",
        cases=cases,
        producer_commit=source_identity()["commit"],
        compiled_source=str(compiled.resolve()),
        compiled_producer_commit=source["producer_commit"],
        source_base_bundle=str(base.resolve()),
        tolerance=backward.TOLERANCE,
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)


def validate(root, manifest):
    training = manifest.get("training_lora_strided")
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
            "training_lora_base",
        )
    )
    if (
        training["format"] != "modelos-native-lora-strided-v1"
        or len(cases) != 56
        or training["tolerance"] != backward.TOLERANCE
    ):
        raise ValueError("Changed strided coverage")
    for i, c in enumerate(cases):
        target = "q" if i % 2 == 0 else "v"
        width = 2048 if target == "q" else 1024
        expected = [
            dict(buffer="input", add=128, bytes=8),
            dict(buffer="delta", add=0, bytes=8),
            dict(buffer="input", add=128, bytes=8),
            dict(i32=64 * width, bytes=4),
            dict(u64=0, bytes=8),
            dict(u64=0, bytes=8),
        ]
        if (
            c["index"] != i
            or c["slot"] != first + i
            or c["layer"] != i // 2
            or c["target"] != target
            or c["start"] != (0 if target == "q" else 3072)
            or c["width"] != width
            or c["shape"] != [64, 4096]
            or c["valid_columns"] != 4096
            or c["grid"] != [128, 1, 1]
            or c["block"] != [128, 1, 1]
            or c["dynamic_shared"] != 0
            or c["cubin"] != f"optimizer-strided_{target}.cubin"
            or c["output_bytes"] != PAYLOAD
            or c["prior_slot"] != (first + i - 1 if target == "v" else 0)
            or c["prior_prefix"] != (128 if target == "v" else 0)
            or c["prior_bytes"] != (PAYLOAD if target == "v" else 0)
            or c["prior_tag"] != "lora-strided"
            or c["parameters"] != expected
            or c["output_payload"] != dict(offset=128, bytes=PAYLOAD, guard=128, guard_byte=165)
        ):
            raise ValueError("Changed strided geometry/aliasing ABI")
        if optimizer_native.parameter_sizes(Path(root) / c["cubin"], c["entry"]) != [
            8,
            8,
            8,
            4,
            8,
            8,
        ]:
            raise ValueError("Changed strided cubin ABI")
        for name, size in dict(
            input=PAYLOAD + 256, delta=64 * width * 2, reference=PAYLOAD, output=PAYLOAD + 256
        ).items():
            item = c["buffers"][name]
            p = Path(root) / item["file"]
            if (
                Path(item["file"]).name != item["file"]
                or p.is_symlink()
                or item["bytes"] != size
                or p.stat().st_size != size
            ):
                raise ValueError("Changed strided tensor extent")
    return cases


def metrics(actual, reference, c, root):
    before = (Path(root) / c["buffers"]["input"]["file"]).read_bytes()[128:-128]
    start, end = c["start"] * 2, (c["start"] + c["width"]) * 2
    untouched_rows_changed = 0
    for row in range(64):
        at = row * 8192
        if (
            actual[at : at + start] != before[at : at + start]
            or actual[at + end : at + 8192] != before[at + end : at + 8192]
        ):
            untouched_rows_changed += 1
    return dict(backward.metrics(actual, reference, c), untouched_rows_changed=untouched_rows_changed)


def cuda(root, manifest, api, fixtures):
    return optimizer_native.cuda(
        root,
        manifest,
        api,
        fixtures,
        cases=validate(root, manifest),
        tag_prefix="lora-strided",
        compare_reference=lambda a, b, c: metrics(a, b, c, root),
        inplace_buffer="input",
    )


def emit_header(root, manifest, lines):
    cases = validate(root, manifest)

    def blob(symbol, file):
        path = (Path(root) / file).resolve()
        size = path.stat().st_size
        asm = f".pushsection .rodata\n.balign 8\n.global {symbol}\n{symbol}:\n.incbin {json.dumps(str(path))}\n.popsection\n"
        lines.extend([f"extern const u8 {symbol}[{size}];", "__asm__(" + json.dumps(asm) + ");"])

    for target in ("q", "v"):
        if cases:
            blob("m7_strided_" + target, f"optimizer-strided_{target}.cubin")
    for c in cases:
        slot = c["slot"]
        for name in ("input", "delta"):
            blob(f"m7_strided_{slot}_{name}", c["buffers"][name]["file"])
        lines.append(
            f"static const struct native_input m7_strided_inputs_{slot}[]={{"
            + ",".join(
                "{" + f"m7_strided_{slot}_{name},{c['buffers'][name]['bytes']}" + "}"
                for name in ("input", "delta")
            )
            + "};"
        )
        args = []
        for p in c["parameters"]:
            args.append(
                "{" + f"{0 if p['buffer'] == 'input' else 1},{p.get('add', 0)},0,8" + "}"
                if "buffer" in p
                else "{-1,0," + str(p.get("i32", 0)) + "," + str(p["bytes"]) + "}"
            )
        lines.append(
            f"static const struct native_argument m7_strided_args_{slot}[]={{"
            + ",".join(args)
            + "};"
        )
        lines.append(f"static const u32 m7_strided_shape_{slot}[]={{{c['start']},{c['width']}}};")
    return cases


def case_lines(root, cases):
    for c in cases:
        slot = c["slot"]
        symbol = "m7_strided_" + c["target"]
        yield (
            "{"
            + f"{symbol},sizeof({symbol}),"
            + json.dumps(c["entry"])
            + ","
            + json.dumps(str(Path(root) / c["cubin"]))
            + ",{128,1,1},{128,1,1},0,"
            + f"m7_strided_inputs_{slot},2,m7_strided_args_{slot},6,128,{PAYLOAD},11,m7_strided_shape_{slot},{slot},{c['prior_slot']},{c['prior_prefix']},{c['prior_bytes']}"
            + "},"
        )


def compare(root, manifest, oracle, directory):
    result = backward.compare(
        root,
        manifest,
        oracle,
        directory,
        cases=validate(root, manifest),
        retirement="M7_LORA_STRIDED_RETIRED",
        kind=0,
    )
    result["boundary"] = (
        "native in-place strided q/v LoRA components; not combined transformer forward or training"
    )
    return result
