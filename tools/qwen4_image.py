#!/usr/bin/env python3
"""Assemble the no-MTP Qwen4-35B-A3B Flash parts disk and its serve receipt."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

SOURCE = ROOT / 'kernels/capture/image/flash-source.json'
DROPPED = {'--mtp': 1, '--spec': 1, '--spec-min-p': 1, '--expert-profile': 1, '--native': 1, '--ple-gguf': 1, '--batch': 1}


def recipe(pack, catalog, shards, tokenizer, cubins, batch=4):
    """The retained Flash recipe re-pointed at this model: its catalogue, two shards, tokenizer
    the three built modules and `--batch` concurrent slots; speculation arguments are dropped (no MTP asset exists)."""
    source = json.loads(SOURCE.read_text())
    data, arguments = source['offload_data'], []
    old = iter(data['arguments'])
    for argument in old:
        if argument in DROPPED:
            next(old)
        else:
            arguments.append(argument)
    data.update(source_pack=str(pack), source_catalog=str(Path(catalog) / 'catalog.bin'),
                tokenizer_directory=str(tokenizer), arguments=arguments + ['--native', '/model/' + shards[0], '--ple-gguf', '/model/' + shards[1], '--batch', str(batch)],
                prefill_kernel_modules=[*data['prefill_kernel_modules'], *map(str, cubins)])
    return source


def tokenizer_receipt(tokenizer):
    """The image.json fields kernels.capture reads, taken from a plain HF directory's config.json
    (the language model's nested `text_config` when present) and tokenizer.json."""
    tokenizer = Path(tokenizer)
    config = json.loads((tokenizer / 'config.json').read_text())
    text = config.get('text_config', config)
    return dict(tokenizer=str(tokenizer / 'tokenizer.json'), model=tokenizer.name, vocab=text['vocab_size'],
                bos=text.get('bos_token_id'), eos=text.get('eos_token_id'))


def assemble(pack, shards, tokenizer, output, boot_disk=None, batch=4):
    """Build cubins, catalogue, recipe, cold inputs and flash-parts.raw in the new directory `output`."""
    import qwen4_kernels
    output = Path(output)
    output.mkdir(parents=True)
    pack = Path(pack).resolve()
    cubins = qwen4_kernels.build(output / 'cubins')
    tokenizer = Path(tokenizer).resolve()
    if not (tokenizer / 'image.json').exists():
        # A plain tokenizer directory (tokenizer.json) is described by a receipt written next to the build.
        described = output / 'tokenizer'
        described.mkdir()
        (described / 'image.json').write_text(json.dumps(tokenizer_receipt(tokenizer)) + '\n')
        tokenizer = described
    produce = lambda *argv: subprocess.run([sys.executable, '-m', 'kernels.capture', *argv], cwd=ROOT,
                                           stdout=subprocess.PIPE, text=True, check=True).stdout
    subprocess.run([sys.executable, str(ROOT / 'tools/gguf_catalog.py'), '--pack', str(pack), '--output', str(output / 'catalog'),
                    *[a for shard in shards for a in ('--gguf', shard)]], check=True, stdout=subprocess.DEVNULL)
    (output / 'recipe.json').write_text(json.dumps(recipe(pack, output / 'catalog', shards, tokenizer, cubins, batch), indent=2) + '\n')
    report = json.loads(produce('flash', str(output / 'recipe.json'), '--output', str(output / 'inputs')))
    produce('parts', '--weights', str(pack), *(['--programs', report['programs']] if report['programs'] else []),
            '--initializer', report['initializer'], '--output', str(output / 'parts'))
    parts = json.loads((output / 'parts/flash-parts.json').read_text())
    receipt = dict(disk=str(Path(boot_disk).resolve()) if boot_disk else None,
                   model_disks=[dict(path=str(pack)), dict(path=parts['path'])])
    (output / 'image.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True, help='ext4 disk holding the two GGUF shards')
    parser.add_argument('--gguf', action='append', required=True, help='GGUF path inside the disk, in shard order (two)')
    parser.add_argument('--tokenizer', type=Path, required=True, help='tokenizer directory with image.json, or a plain one with tokenizer.json')
    parser.add_argument('--boot-disk', type=Path, help='UEFI boot disk to record for tools/serve.py')
    parser.add_argument('--output', type=Path, required=True, help='new directory')
    parser.add_argument('--batch', type=int, default=4, help='concurrent serve slots, 1 to 8')
    args = parser.parse_args()
    if not 1 <= args.batch <= 8:
        parser.error('--batch must be between 1 and 8')
    if len(args.gguf) != 2:
        parser.error('Pass exactly two --gguf shards')
    try:
        print(json.dumps(assemble(args.pack, args.gguf, args.tokenizer, args.output, args.boot_disk, args.batch), indent=2))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(json.dumps(dict(error=f'Missing tokenizer field: {error.args[0]}' if isinstance(error, KeyError) else str(error))), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
