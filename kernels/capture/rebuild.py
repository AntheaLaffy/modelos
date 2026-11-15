"""One offline reconstruction of every selected input from explicit sources.

The caller holds both canonical writer leases. Generated files are partial
input objects in the sole build, never another Image, base or kernel build.
"""
import io
import json
from pathlib import Path
from kernels.capture import native, program
from kernels.capture.flash import prepare as flash
from kernels.capture.source_weights import check as weights
from kernels.capture.source_programs import prepare as programs
from kernels.capture.verify import selected


def prepare(manifest, sources, output):
    from tools.build import native_images
    manifest, sources, output = Path(manifest), Path(sources), Path(output)
    inputs, recipe = json.loads(manifest.read_text()), json.loads(sources.read_text())
    output.mkdir(parents=True, exist_ok=False)
    admitted = selected(manifest)
    rows, _, _ = native_images(inputs)
    models = []
    for index, row in enumerate(rows):
        disk = row['disk']['path']
        source = recipe['native'][disk]
        config = output/(str(index)+'-sources.json')
        config.write_text(json.dumps(source['programs'],indent=2)+'\n')
        rebuilt = programs(row['model']['directory'], config, output/('native-'+str(index)))
        models.append(dict(disk=disk, weights=weights(row['manifest'],disk,source['checkpoint']),
                           programs=rebuilt))
    graphs = []
    for index, row in enumerate(inputs.get('graph_models', [])):
        source = row['parts_manifest']
        config = output/('graph-'+str(index)+'-sources.json')
        config.write_text(json.dumps(recipe['graphs'][source],indent=2)+'\n')
        graphs.append(flash(config,output/('graph-'+str(index)),compare=source))
    boot = recipe['bootstrap']
    metadata = native.promote(boot['producer'],output/'bootstrap')
    program.import_capture(boot['plan'],output/'named',boot['driver'])
    with io.BytesIO() as rebuilt, io.BytesIO() as original:
        new = program.emit(output/'named',rebuilt)
        program.emit(inputs['native_boot']['program']['directory'],original,
                     inputs['native_boot']['program'].get('parameters'))
        if rebuilt.getvalue() != original.getvalue():
            raise ValueError('Original named bootstrap reconstruction differs')
    original_metadata = Path(inputs['native_boot']['directory'])/'bootstrap.json'
    if json.loads(metadata.read_text()) != json.loads(original_metadata.read_text()):
        raise ValueError('Original paired bootstrap metadata differs')
    result = dict(pass_=True, admitted=admitted, models=models, graphs=graphs,
        bootstrap=dict(bytes=new['bytes'],operations=new['operations'],metadata_equal=True),
        source_boundary=recipe['boundary'],
        boundary='Exact offline input reconstruction and original input admission; no Image publication, new base, guest, GPU, inference or performance qualification')
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
