"""Rebuild Flash's cold inputs from the original retained producer recipe.

The weight pack stays readonly. This produces input objects, never a second
model Image. Publication into the sole parts disk remains the `parts` command.
"""
import json
from pathlib import Path
from kernels.capture.image import code_banks, program_templates, initializers
from kernels.capture.image.native_image import copy_input
from kernels.capture.source_weights import Compare


def prepare(recipe, output, *, compare=None):
    recipe, output = Path(recipe), Path(output)
    config = json.loads(recipe.read_text())
    output.mkdir(parents=True, exist_ok=False)
    programs, program = code_banks.prepare(config.get('offload_programs'))
    graph = program_templates.prepare(config['offload_graphs'], output/'graphs.h',
                                 programs=config.get('offload_programs'),
                                 state=config['offload_data'].get('prefill_state'))
    initializer, data = initializers.prepare(config['offload_data'], output/'data.h',
        programs=program['source'] if program is not None else None, graphs=graph['source'])
    report = dict(recipe=str(recipe), programs=str(programs) if programs is not None else None, initializer=str(initializer),
        program=program, graph=graph, data=data,
        boundary='Original Flash cold input producers only; readonly weight pack, no Image publication, guest or GPU execution')
    if compare is not None:
        parts = json.loads(Path(compare).read_text())
        counts = {}
        with Path(parts['path']).open('rb') as stream:
            for kind, source in [('7', programs), ('8', initializer)]:
                span = parts['parts'][kind]
                if (source.stat().st_size if source is not None else 0) != span['bytes']:
                    raise ValueError('Rebuilt Flash input length differs: '+kind)
                if source is None:
                    counts[kind] = 0
                    continue
                stream.seek(span['offset'])
                sink = Compare(stream)
                copy_input(source, sink)
                counts[kind] = sink.bytes
        report['comparison'] = dict(pass_=True, compared_bytes=counts)
    (output/'rebuild.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
