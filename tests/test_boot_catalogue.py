"""Dynamic boot records -> actual Rust decoder; no GPU or model payload copies."""
from pathlib import Path
import json,struct,subprocess,tempfile,unittest,zlib
from kernels.capture.image.disk import prepare
from kernels.capture.image.flash_parts import prepare as parts
from kernels.capture.image.model_disk import device_name,device_index
from tools.build import graph_images
from tools.paths import paths
from tests.support.flash_image import encode,source_catalog,programs,tensors
from kernels.capture.image.flash_descriptor import CONTEXT_FIELDS
ROOT=Path(__file__).resolve().parents[1]

class BootCatalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(['cargo','build','--manifest-path',str(ROOT/'os/Cargo.toml'),'--example','boot-catalogue-decoder'],cwd=ROOT,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        cls.decoder=paths['build']/'cargo/debug/examples/boot-catalogue-decoder'
    def decode(self,path):return subprocess.run([str(self.decoder),str(path)],capture_output=True,text=True)
    def models(self,root,count,native=()):
        rows=[]
        for i in range(count):
            target=root/str(i);target.mkdir();pack=target/'pack';pack.write_bytes(bytes(1024));code=target/'code';code.write_bytes(bytes(4096));init=target/'init'
            catalogue=source_catalog(1024,512);prefix=b'original'+catalogue
            init.write_bytes(prefix+encode(payload_bytes=len(prefix),name='Graph'+str(i),key=2+i,context=8192,vocab=100,programs=programs(),data=tensors(0x100000),controls=tensors(0x200000),catalog=dict(offset=8,bytes=len(catalogue))))
            parts(pack,code,init,target/'parts');rows.append(dict(parts_manifest=str(target/'parts/flash-parts.json')))
        return graph_images(dict(graph_models=rows),native)
    def test_many_graphs_and_arenas_have_no_fixed_descriptor_slots(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);graphs=self.models(root,8);segments=[]
            for graph in graphs:segments.extend((k,0,Path(graph['parts_disk']['path'])) for k in (7,8))
            arenas=[(4096+i*8192,4096,4) for i in range(7)];out=root/'out';out.mkdir()
            image=prepare(out,root/'images',segments,arenas,external_graphs=graphs)
            raw=image.read_bytes();self.assertEqual(len(raw),1024);self.assertEqual(struct.unpack_from('<I',raw,8)[0],5)
            result=self.decode(image);self.assertEqual(result.returncode,0,result.stderr);decoded=json.loads(result.stdout)
            self.assertEqual((decoded['arenas'],decoded['segments'],len(decoded['models'])),(7,16,8))
            self.assertEqual(decoded['models'],[[8,2*i+2,2*i+1] for i in range(8)])
            self.assertEqual(prepare(out,root/'images',segments,arenas,True,external_graphs=graphs),image)
            # A real CRC check, then semantic checks even with a valid CRC.
            bad=root/'bad';changed=bytearray(raw);changed[100]^=1;bad.write_bytes(changed);self.assertNotEqual(self.decode(bad).returncode,0)
            for at,value in [(24,512),(32+40+36,2)]:
                changed=bytearray(raw);struct.pack_into('<I',changed,at,value);struct.pack_into('<I',changed,12,0);struct.pack_into('<I',changed,12,zlib.crc32(changed));bad.write_bytes(changed)
                self.assertNotEqual(self.decode(bad).returncode,0)
            wrong=[dict(g) for g in graphs];wrong[0]=dict(wrong[0],bytes=2048)
            with self.assertRaises(ValueError):prepare(out,root/'images',segments,arenas,external_graphs=wrong)
    def test_graph_identity_and_device_ordinals_are_explicit(self):
        for n in [0,7,8,25,26,27,701,702,0xfffffffe]:self.assertEqual(device_index(device_name(n)),n)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);graphs=self.models(root,2);self.assertEqual([g['model']['key'] for g in graphs],[2,3]);self.assertEqual([g['model']['name'] for g in graphs],['Graph0','Graph1'])
            with self.assertRaises(ValueError):graph_images(dict(graph_models=[dict(parts_manifest=str(root/'0/parts/flash-parts.json'))]*2),[])

    def test_registered_only_graph_reaches_the_same_boot_decoder(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);pack=root/'pack';pack.write_bytes(bytes(1024));init=root/'init'
            context=dict.fromkeys(CONTEXT_FIELDS,0)
            context.update(local_window=0x200000000,shared_window=0x300000000,local_bytes=4096,valid_bytes=4096,pool_bytes=4096)
            catalogue=source_catalog(1024,512);prefix=b'original'+catalogue
            init.write_bytes(prefix+encode(payload_bytes=len(prefix),name='Registered',context=8192,vocab=100,
                programs=None,graphs=dict(context=context,templates=[]),data=tensors(0x100000),
                controls=tensors(0x200000),catalog=dict(offset=8,bytes=len(catalogue))))
            parts(pack,None,init,root/'parts')
            graphs=graph_images(dict(graph_models=[dict(parts_manifest=str(root/'parts/flash-parts.json'))]),[])
            self.assertEqual(graphs[0]['parts_disk']['parts']['7']['bytes'],0)
            # Its marker need not consume a byte of the initializer interval.
            graphs[0]['parts_disk']['parts']['7']['offset']=1024
            segments=[(kind,0,Path(graphs[0]['parts_disk']['path'])) for kind in (7,8)]
            out=root/'out';out.mkdir()
            image=prepare(out,root/'images',segments,[],external_graphs=graphs)
            result=self.decode(image);self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout),dict(models=[[8,2,1]],arenas=0,segments=2))

    def test_native_and_graph_models_can_share_one_readonly_weight_source(self):
        from kernels.capture.image.flash_parts import source_identity
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);native=root/'native';native.write_bytes(bytes(512))
            disk=dict(path=str(native),bytes=512,device='vda');base=[dict(manifest=dict(catalog=dict(key=1,name='Native')),disk=disk)]
            self.models(root,2,base)
            first=root/'0/parts/flash-parts.json';second=root/'1/parts/flash-parts.json'
            meta=json.loads(second.read_text());meta['weights']=source_identity(root/'0/pack');second.write_text(json.dumps(meta))
            graphs=graph_images(dict(graph_models=[dict(parts_manifest=str(p)) for p in (first,second)]),base)
            self.assertEqual([g['device'] for g in graphs],['vdb','vdb'])
            segments=[(6,0,native)]+[(k,0,Path(g['parts_disk']['path'])) for g in graphs for k in (7,8)]
            out=root/'out';out.mkdir();image=prepare(out,root/'images',segments,[],external_natives=[disk],external_graphs=graphs)
            result=self.decode(image);self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)['models'],[[6,1,0],[8,3,2],[8,4,2]])
