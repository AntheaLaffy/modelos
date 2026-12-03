"""Build Images from original checkpoint, kernel and capture inputs.

This command owns offline production. The canonical build consumes its
published Images and the runtime performs activation and inference.
"""
import argparse
import json
from pathlib import Path
from tools.paths import build_locks, paths


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    mmq = commands.add_parser('mmq', help='Read unchanged ggml MMQ launch metadata through Rust')
    mmq.add_argument('device', type=int)
    mmq.add_argument('types', type=int, nargs='+')
    flash = commands.add_parser('flash', help='Rebuild original Flash cold inputs from an explicit recipe')
    flash.add_argument('recipe', type=Path)
    flash.add_argument('--output', type=Path, required=True)
    flash.add_argument('--compare-parts', type=Path)
    record = commands.add_parser('record-programs', help='Retain explicitly selected original Image ELF inputs without regenerating code')
    record.add_argument('image', type=Path)
    record.add_argument('--roles', nargs='+', required=True)
    record.add_argument('--output', type=Path, required=True)
    sources = commands.add_parser('native-source', help='Rebuild/check native ELF and rotary inputs from explicit original sources')
    sources.add_argument('image', type=Path)
    sources.add_argument('--sources', type=Path, required=True)
    sources.add_argument('--output', type=Path, required=True)
    rebuild = commands.add_parser('rebuild', help='Reconstruct all selected inputs against explicit retained sources without publishing Images')
    rebuild.add_argument('manifest', type=Path)
    rebuild.add_argument('--sources', type=Path, required=True)
    rebuild.add_argument('--output', type=Path, required=True)
    selected = commands.add_parser('inputs', help='Describe the selected build inputs and their producers')
    selected.add_argument('manifest', type=Path)
    verify = commands.add_parser('verify', help='Re-encode selected bootstrap and model directories without replacing Images')
    verify.add_argument('manifest', type=Path)
    verify.add_argument('--checkpoints', type=Path, help='Explicit disk-path to original checkpoint mapping; compare every tensor byte')
    verify.add_argument('--plan-only', action='store_true', help='Validate checkpoint ranges without reading tensor bodies')
    import_boot = commands.add_parser('import-boot', help='Import original compiled bring-up operations into the named input format')
    import_boot.add_argument('plan', type=Path)
    import_boot.add_argument('--driver', type=Path, required=True)
    import_boot.add_argument('--output', type=Path, required=True)
    promote = commands.add_parser('promote-boot', help='Regenerate paired native bootstrap metadata from its original producer receipt')
    promote.add_argument('producer', type=Path)
    promote.add_argument('--output', type=Path, required=True)
    boot = commands.add_parser('boot', help='Emit the paired named bootstrap from its retained inputs')
    boot.add_argument('manifest', type=Path)
    boot.add_argument('--output', type=Path, required=True)
    weights = commands.add_parser('weights', help='Pack semantic tensors from original checkpoint shards')
    weights.add_argument('checkpoint', type=Path)
    weights.add_argument('configuration', type=Path)
    weights.add_argument('--output', type=Path, required=True)
    native = commands.add_parser('image', help='Assemble the model Image from tensor and ELF inputs')
    native.add_argument('--weights', type=Path, required=True)
    native.add_argument('--programs', type=Path, required=True)
    native.add_argument('--rotary', type=Path)
    native.add_argument('--numerical', type=Path, required=True)
    native.add_argument('--catalog', type=Path, required=True)
    native.add_argument('--output', type=Path, required=True)
    finetune = commands.add_parser('finetune', help="Assemble a full-weight fine-tune's Image from its weights and its base Image's Programs")
    finetune.add_argument('base', type=Path)
    finetune.add_argument('--weights', type=Path, required=True)
    finetune.add_argument('--catalog', type=Path, required=True)
    finetune.add_argument('--output', type=Path, required=True)
    rebind = commands.add_parser('rebind', help='Replace one Image Program bank in place, preserving learned tensors')
    rebind.add_argument('image', type=Path)
    rebind.add_argument('--programs', type=Path, required=True)
    rebind.add_argument('--attention-maximum', type=int, required=True)
    rebind.add_argument('--dry-run', action='store_true')
    rebind.add_argument('--resume', action='store_true', help="Finish this producer's explicitly invalidated old Image")
    publish = commands.add_parser('publish', help='Publish a self-describing directory from original banks')
    publish.add_argument('source', type=Path)
    publish.add_argument('--catalog', type=Path, required=True)
    publish.add_argument('--output', type=Path, required=True)
    code = commands.add_parser('programs', help='Pack unchanged production ELF entries from a manifest')
    code.add_argument('manifest', type=Path)
    code.add_argument('--output', type=Path, required=True)
    parts = commands.add_parser('parts', help='Assemble cold programs and initializers beside one original pack')
    parts.add_argument('--weights', type=Path, required=True)
    parts.add_argument('--programs', type=Path, help='Optional opaque Program payload for retained captured Images')
    parts.add_argument('--initializer', type=Path, required=True)
    parts.add_argument('--output', type=Path, required=True)
    reference = commands.add_parser('reference', help='Record outputs from the original running worker')
    reference.add_argument('manifest', type=Path)
    reference.add_argument('--url', required=True)
    reference.add_argument('--output', type=Path, required=True)
    environment = commands.add_parser('environment', help='Prepare the pinned host capture/build environment')
    environment.add_argument('arguments', nargs=argparse.REMAINDER)
    return root


def selected_inputs(manifest):
    """Use the build's own admission functions; this never rebuilds an Image."""
    from tools.build import native_images, graph_images
    from kernels.capture.image.model_disk import reference_input
    value = json.loads(Path(manifest).read_text())
    native, tokenizer, _ = native_images(value)
    graphs = graph_images(value, native)
    boot = value['native_boot']
    original = json.loads((Path(boot['directory'])/'bootstrap.json').read_text())
    reference, case = reference_input(value)
    return dict(
        bootstrap=dict(inputs=boot, producer='boot', recordings=original['captures']),
        models=[dict(disk=row['disk'], producers=['weights', 'programs', 'image', 'publish'],
                     source=row['manifest'].get('checkpoint'),
                     original_inputs=row['manifest'].get('inputs')) for row in native],
        graphs=[dict(inputs=row, producer='parts') for row in graphs],
        tokenizer=str(tokenizer), reference=dict(path=str(reference), producer='reference',
            batch=case['batch'], input_length=case['input_length'], outputs=case['outputs']),
        boundary='Selected original inputs and offline producers; no capture or guest execution')


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'environment':
        from kernels.capture.environment.environment import main as environment
        previous = sys.argv
        try:
            sys.argv = [previous[0], *argv[1:]]
            return environment()
        finally:
            sys.argv = previous
    arguments = parser().parse_args(argv)
    if arguments.command == 'reference':
        from kernels.capture.oracle import reference
        result = reference(arguments.url, arguments.manifest, arguments.output)
        print(json.dumps(result, indent=2))
        return 0
    if arguments.command in ('inputs', 'verify', 'rebuild'):
        with build_locks(paths['build']):
            if arguments.command == 'rebuild':
                from kernels.capture.rebuild import prepare
                result = prepare(arguments.manifest, arguments.sources, arguments.output)
            elif arguments.command == 'verify':
                from kernels.capture.verify import selected
                result = selected(arguments.manifest)
                if arguments.checkpoints:
                    from kernels.capture.source_weights import check
                    from tools.build import native_images
                    sources = json.loads(arguments.checkpoints.read_text())
                    rows, _, _ = native_images(json.loads(arguments.manifest.read_text()))
                    result['source_weights'] = [check(row['manifest'], row['disk']['path'],
                        sources[row['disk']['path']], compare=not arguments.plan_only) for row in rows]
            else:
                result = selected_inputs(arguments.manifest)
    else:
        # Offline publication uses the same writer leases as the sole builder.
        # A live guest keeps its shared leases until teardown.
        with build_locks(paths['build'], exclusive=True):
            if arguments.command == 'flash':
                from kernels.capture.flash import prepare
                result = prepare(arguments.recipe, arguments.output, compare=arguments.compare_parts)
            elif arguments.command == 'record-programs':
                from kernels.capture.source_programs import record
                result = record(arguments.image, arguments.roles, arguments.output)
            elif arguments.command == 'native-source':
                from kernels.capture.source_programs import prepare
                result = prepare(arguments.image, arguments.sources, arguments.output)
            elif arguments.command == 'mmq':
                from kernels.capture.mmq import table
                result = table(paths['build']/'capture/mmq', arguments.device, arguments.types)
            elif arguments.command == 'import-boot':
                from kernels.capture.program import import_capture
                result = import_capture(arguments.plan, arguments.output, arguments.driver)
            elif arguments.command == 'promote-boot':
                from kernels.capture.native import promote
                result = dict(manifest=str(promote(arguments.producer, arguments.output)))
            elif arguments.command == 'boot':
                from kernels.capture.native import prepare_program
                value = json.loads(arguments.manifest.read_text())
                plan, _, receipt = prepare_program(value['native_boot'], arguments.output)
                result = dict(path=str(plan), receipt=receipt)
            elif arguments.command == 'weights':
                from models.qwen3.producer import prepare
                result = prepare(arguments.checkpoint, arguments.configuration, arguments.output)
            elif arguments.command == 'image':
                from kernels.capture.image.native_image import prepare
                from tools.arch.publish import with_records
                base = Path(str(arguments.output) + '.base')
                result = prepare(arguments.weights, arguments.programs, base,
                    rotary=arguments.rotary, numerical=arguments.numerical,
                    runtime_metadata=True, catalog=arguments.catalog)
                with_records([(base, arguments.output)])
            elif arguments.command == 'finetune':
                from kernels.capture.image.native_finetune import prepare
                from tools.arch.publish import with_records
                base = Path(str(arguments.output) + '.base')
                result = prepare(arguments.base, arguments.weights, arguments.catalog, base)
                with_records([(base, arguments.output)])
                result = dict(output=str(arguments.output), catalog=result['catalog'],
                              payload=result['payload'], base_image=result['base_image'])
            elif arguments.command == 'rebind':
                from kernels.capture.image.rebind import replace
                result = replace(arguments.image, arguments.programs, arguments.attention_maximum,
                    dry_run=arguments.dry_run, resume=arguments.resume)
            elif arguments.command == 'publish':
                from kernels.capture.image.native_descriptor import publish_v3
                result = publish_v3(arguments.source, arguments.output, arguments.catalog)
            elif arguments.command == 'programs':
                from kernels.capture.image.native_programs import pack
                value = json.loads(arguments.manifest.read_text())
                result = pack(value['entries'], arguments.output, family=value.get('family'))
            elif arguments.command == 'parts':
                from kernels.capture.image.flash_parts import prepare
                result = prepare(arguments.weights, arguments.programs, arguments.initializer, arguments.output)
    print(json.dumps(result, indent=2))
    return 0
