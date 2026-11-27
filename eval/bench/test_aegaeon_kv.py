"""Actual CPU tensor bytes and native connector metadata, no GPU proof."""
from types import SimpleNamespace as NS
from threading import RLock
import unittest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import FullAttentionSpec
from eval.bench.aegaeon_kv import KVBlockStore, block_regions
from eval.bench.aegaeon_connector import AegaeonKVConnector
from eval.bench.aegaeon_residency import TurnResidency


def config():
    spec=FullAttentionSpec(block_size=2,num_kv_heads=1,head_size=1,dtype=torch.float16)
    return NS(kv_cache_groups=[NS(kv_cache_spec=spec)])


def connector():
    return AegaeonKVConnector(NS(kv_transfer_config=NS()),KVConnectorRole.SCHEDULER,config())


class KVCheckpointTests(unittest.TestCase):
    def test_shared_prefix_and_partial_tail_restore_to_different_blocks(self):
        region=torch.arange(32,dtype=torch.uint8).view(8,4)
        original=region.clone();events=[]
        store=KVBlockStore({'kv':region},2,lambda:events.append('sync'))
        self.assertEqual(store.capture([('a',3,(0,1)),('b',4,(0,2))]),{'a':3,'b':4})
        self.assertEqual(store.payloads['kv'].shape,(3,4))
        region[:6].zero_()
        store.restore('a',(4,5))
        self.assertTrue(torch.equal(region[4:6],original[:2]))
        store.restore('b',(2,3))
        self.assertTrue(torch.equal(region[2],original[0]))
        self.assertTrue(torch.equal(region[3],original[2]))
        self.assertTrue(torch.equal(region[6:],original[6:]))
        self.assertEqual(len(events),4)

    def test_offloaded_batch_survives_capture_of_reused_gpu_block_ids(self):
        region=torch.arange(40,dtype=torch.uint8).view(10,4);original=region[:2].clone()
        store=KVBlockStore({'kv':region},2,lambda:None)
        store.capture([('a',3,(0,1))])
        region[:2].fill_(99)
        self.assertEqual(store.capture([('b',3,(0,1))],retain=('a','b')),{'a':3,'b':3})
        store.restore('a',(4,5));store.restore('b',(6,7))
        self.assertTrue(torch.equal(region[4:6],original))
        self.assertTrue(torch.all(region[6:8]==99))
        import weakref
        previous=weakref.ref(store.checkpoints['a'].buffers['kv'])
        store.discard(['a']);self.assertIsNone(previous())
        self.assertEqual(set(store.checkpoints),{'b'})

    def test_catalog_retains_only_live_offloaded_requests(self):
        c=connector();c.publish_checkpoints([('a',3,(0,1))])
        c.publish_checkpoints([('b',2,(2,))],live_ids=('a','b'))
        self.assertEqual(c.catalog,{'a':3,'b':2})
        c.publish_checkpoints([],live_ids=('b',))
        self.assertEqual(c.catalog,{'b':2})

    def test_failed_capture_does_not_publish_half_a_generation(self):
        region=torch.arange(16,dtype=torch.uint8).view(4,4)
        store=KVBlockStore({'kv':region},2,lambda:None)
        store.capture([('old',2,(0,))]);saved=store.payloads['kv'].clone()
        def fail(dst,src):raise RuntimeError('copy failure')
        store.copy_row=fail
        with self.assertRaisesRegex(RuntimeError,'copy failure'):
            store.capture([('new',3,(1,2))])
        self.assertEqual(set(store.checkpoints),{'old'})
        self.assertTrue(torch.equal(store.payloads['kv'],saved))

    def test_metadata_and_copy_bounds_precede_release_or_ready(self):
        region=torch.zeros((4,4),dtype=torch.uint8);store=KVBlockStore({'kv':region},2,lambda:None)
        with self.assertRaises(ValueError):store.capture([('a',5,(0,1))])
        store.capture([('a',3,(0,1))])
        with self.assertRaises(ValueError):store.restore('a',(2,))
        store.discard(['a']);self.assertFalse(store.payloads)

    def test_native_placement_views_alias_only_the_declared_regions(self):
        backing=torch.arange(32,dtype=torch.uint8)
        placement=NS(layers=['k','v'],offset=0,layer_stride=16,block_stride=4)
        cfg=NS(num_blocks=4,kv_cache_tensors=[placement,placement])
        regions=block_regions(cfg,{'k':backing,'v':backing})
        self.assertEqual(len(regions),2)
        a,b=regions.values();a[2,1]=77;b[1,2]=88
        self.assertEqual(backing[9].item(),77);self.assertEqual(backing[22].item(),88)

    def test_native_connector_restores_non_aligned_boundary_once(self):
        c=connector();c.publish_checkpoints([('a',3,(0,1))])
        request=NS(request_id='a',num_tokens=4)
        self.assertEqual(c.get_num_new_matched_tokens(request,0),(3,True))
        self.assertEqual(c.get_num_new_matched_tokens(request,2),(1,True))
        c.update_state_after_alloc(request,NS(get_block_ids=lambda:([4,5],)),3)
        metadata=c.build_connector_meta(None);self.assertFalse(c.build_connector_meta(None).loads)
        rows=torch.arange(32,dtype=torch.uint8).view(8,4);c.store=KVBlockStore({'kv':rows},2,lambda:None)
        expected=rows[:2].clone();c.store.capture([('a',3,(0,1))]);rows[4:6].zero_()
        c.bind_connector_metadata(metadata);c.start_load_kv(None)
        self.assertTrue(torch.equal(rows[4:6],expected))
        self.assertEqual(c.get_finished(set()),(None,{'a'}))
        self.assertEqual(c.get_finished(set()),(None,None))
        c.request_finished(request,[4,5]);self.assertEqual(c.get_num_new_matched_tokens(request,0),(0,False))

    def test_native_factory_resolves_the_connector_without_an_engine(self):
        from vllm.config.kv_transfer import KVTransferConfig
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
        transfer=KVTransferConfig(kv_connector='AegaeonKVConnector',kv_role='kv_both',
                                  kv_connector_module_path='eval.bench.aegaeon_connector')
        self.assertIs(KVConnectorFactory.get_connector_class(transfer),AegaeonKVConnector)
        self.assertFalse(AegaeonKVConnector.__abstractmethods__)

    def test_failed_restore_never_acknowledges_ready(self):
        c=connector();c.publish_checkpoints([('a',3,(0,1))])
        c.update_state_after_alloc(NS(request_id='a'),NS(get_block_ids=lambda:([2],)),3)
        c.bind_connector_metadata(c.build_connector_meta(None))
        c.store=KVBlockStore({'kv':torch.zeros((4,4),dtype=torch.uint8)},2,lambda:None)
        c.store.capture([('a',3,(0,1))])
        with self.assertRaises(ValueError):c.start_load_kv(None)
        self.assertEqual(c.get_finished(set()),(None,None))


class ResidencyTests(unittest.TestCase):
    def fixture(self,capture_ok=True):
        events=[];c=connector()
        request=NS(request_id='a',num_computed_tokens=3)
        scheduler=NS(requests={'a':request},connector=c,kv_cache_manager=NS(get_blocks=lambda rid:NS(get_block_ids=lambda:([0,1],))))
        def rpc(method,args):
            events.append('capture')
            return [{'a':3}] if capture_ok else [{}]
        executor=NS(collective_rpc=rpc,sleep=lambda level:events.append(('sleep',level)))
        def reset(**kw):
            events.append(('release',kw));request.num_computed_tokens=0;return True
        core=NS(vllm_config=NS(model_config=NS(enable_sleep_mode=True)),scheduler=scheduler,model_executor=executor,
                pause_scheduler=lambda **kw:events.append(('pause',kw)),resume_scheduler=lambda:events.append('resume'),
                reset_prefix_cache=reset,wake_up=lambda:events.append('wake'))
        pool=NS(page_allocator=NS(stop_prealloc_thread=lambda:events.append('stop'),start_prealloc_thread=lambda:events.append('start')),
                trim=lambda:events.append('trim'))
        stepper=NS(core=core,scheduler=scheduler,_lock=RLock(),_stepping=False)
        return TurnResidency(stepper,[pool]),events,request,c

    def test_capture_acknowledgement_precedes_kv_release_and_weights_sleep(self):
        r,events,request,c=self.fixture();r.park()
        self.assertTrue(r.parked);self.assertEqual(c.catalog,{'a':3})
        self.assertEqual(events,[('pause',{'mode':'keep','clear_cache':False}),'capture',
                         ('release',{'reset_running_requests':True,'reset_connector':False}),
                         'stop','trim',('sleep',1)])
        r.park();self.assertEqual(events.count('capture'),1)
        r.wake();self.assertEqual(events[-2:],['wake','start']);self.assertFalse(r.parked)
        self.assertIs(r.stepper.scheduler.requests['a'],request)

    def test_same_model_batch_handoff_keeps_weights_resident(self):
        r,events,request,c=self.fixture();r.park(sleep_weights=False)
        self.assertTrue(r.parked);self.assertFalse(r.weights_parked)
        self.assertNotIn(('sleep',1),events)
        r.wake();self.assertEqual(events[-2:],['resume','start'])
        self.assertNotIn('wake',events)

    def test_kv_only_park_can_upgrade_without_recapturing_offloaded_state(self):
        r,events,request,c=self.fixture();r.park(sleep_weights=False)
        r.park();self.assertTrue(r.weights_parked)
        self.assertEqual(events.count('capture'),1)
        self.assertEqual(events.count(('sleep',1)),1)
        r.wake();self.assertEqual(events[-2:],['wake','start'])

    def test_incomplete_capture_retains_original_state_and_resumes(self):
        r,events,request,c=self.fixture(False)
        with self.assertRaisesRegex(RuntimeError,'Incomplete'):r.park()
        self.assertEqual(request.num_computed_tokens,3);self.assertFalse(c.catalog)
        self.assertEqual(events[-1],'resume')
        self.assertNotIn('trim',events);self.assertFalse(r.parked)

    def test_disabled_weight_allocator_is_not_reported_as_resident_swap(self):
        r,events,request,c=self.fixture();r.stepper.core.vllm_config.model_config.enable_sleep_mode=False
        with self.assertRaises(ValueError):TurnResidency(r.stepper,[])
        self.assertFalse(events)


if __name__ == '__main__':
    assert not torch.cuda.is_initialized()
    unittest.main()
