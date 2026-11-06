#!/usr/bin/env python3
"""Validate the recorded TCP/GPU acceptance without trusting console PASS alone."""
import argparse, hashlib, json, re, subprocess
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('/workspaces/repository'))
    p.add_argument('--build',type=Path,default=Path('/workspaces/build/gpu-serve/modelos-l1-efi'))
    a=p.parse_args();report=a.repo/'docs/gpu-serve'
    manifest=json.loads((report/'l1-tcp-result.json').read_text())
    result=json.loads((report/'l1-tcp-acceptance.json').read_text())
    reference=json.loads((a.repo/'docs/minimal-serve/reference.json').read_text())
    text=(report/'l1-tcp.log').read_text()
    assert manifest['pass'] and manifest['tcp_pass'] and manifest['qemu_exit']==0
    assert manifest['tcp_client_exit']==manifest['tcp_drain_exit']==0
    assert manifest['after']['0000:02:00.0']['vendor']=='0x10de'
    assert manifest['guest_mib']<=32768 and manifest['vcpus']==4
    assert '-initrd' not in manifest['command'] and 'virtio-net-pci,netdev=n0' in manifest['command']
    assert result['pass'] and result['ring0_no_userspace']
    assert len(result['correctness'])==5
    for run,case in zip(result['correctness'],reference['cases']):
        assert run['reason']==0 and run['output_ids']==case['output_ids']
    assert len(result['concurrent_and_cancel'])==5
    for i,(run,case) in enumerate(zip(result['concurrent_and_cancel'],reference['cases'])):
        assert run['output_ids']==case['output_ids'][:len(run['output_ids'])]
        if i==4:assert run['reason']==1 and 4<=len(run['output_ids'])<64
        else:assert run['reason']==0 and len(run['output_ids'])==64
    for key in ('after_concurrent','after_100','final'):
        state=result[key]
        assert state['active']==state['live']==state['arena_bytes']==state['userspace_tasks']==0
        assert state['admitted']==state['released']
    assert [x['streams'] for x in result['functional_rates']]==[1,4]
    assert all(x['tokens_per_second']>0 for x in result['functional_rates'])
    assert result['after_100']['admitted']==110 and result['final']['admitted']==115
    assert result['final']['peak_active']>=5 and all(x>0 for x in result['final']['worker_steps'])
    for cpu in range(4):assert f'SERVE_WORKER cpu={cpu} actual_cpu={cpu} cpl=0 mm=none' in text
    assert 'L1_RM_CONTEXT cpl=0 mm=none' in text and 'pid1_mm=none' in text
    assert 'L1_RM_TCP_HANDOFF retained=1 no_userspace=1' in text
    assert text.count('L1_GPU_TCP_PERSISTENT_READY ctas=4 arenas=8')==1
    assert 'no_libcuda=1 launches=1' in text and 'L1_RM_FREE status=0x00000000 tcp_drain=1' in text
    assert 'L1_GPU_TCP_DRAIN release=1 owners=0' in text and 'Kernel panic' not in text
    drain=re.search(r'L1_GPU_TCP_DRAIN release=1 owners=0 steps=(\d+),(\d+),(\d+),(\d+)',text)
    assert drain
    gpu_steps=list(map(int,drain.groups()))
    cpu_steps=result['final']['worker_steps']
    assert all(g>=c for g,c in zip(gpu_steps,cpu_steps)) and 0<=sum(gpu_steps)-sum(cpu_steps)<=1
    owners={};acquired=[];released=[];addresses={}
    pattern=r'L1_GPU_ARENA_(ACQUIRE|RELEASE) slot=(\d+) request=(\d+)([^\n]*)'
    for op,slot,request,rest in re.findall(pattern,text):
        slot,request=int(slot),int(request);assert 0<=slot<8
        if op=='ACQUIRE':
            assert slot not in owners;owners[slot]=request;acquired.append(request)
            address=int(re.search(r'gpu=0x([0-9a-f]+)',rest)[1],16)
            assert slot not in addresses or addresses[slot]==address
            addresses[slot]=address
        else:
            assert owners.pop(slot)==request and 'canaries=32 owner=0' in rest
            released.append(request)
    assert not owners and len(acquired)==len(released)==115 and sorted(acquired)==sorted(released)
    assert len(addresses)>=5 and len(set(addresses.values()))==len(addresses)
    audit=json.loads(subprocess.check_output(['python3',str(a.repo/'kernel/audit-entry.py'),str(a.build/'vmlinux')],text=True))
    assert not audit['remaining_user_entry_symbols'] and not audit['cpu_syscall_return_instructions']
    members=subprocess.check_output(['llvm-ar','t',str(a.build/'init/modelos_serve/built-in.a')],text=True).splitlines()
    assert any(x.endswith('serve_core.o') for x in members) and not any(x.endswith('qwen_fp.o') for x in members)
    symbols=subprocess.check_output(['nm',str(a.build/'vmlinux')],text=True)
    assert not re.search(r'\b(q_begin|q_layer|q_logits|l1_cases)$',symbols,re.M)
    assert re.search(r'\bmodelos_gpu_step$',symbols,re.M)
    image=a.build/'arch/x86/boot/bzImage'
    assert sha(image)==manifest['image_sha256']==result['binary_checks']['image_sha256']
    record=dict(pass_=True,classification='functional TCP/GPU equivalence and lifecycle; not a performance claim',
        golden_tokens=320,concurrent_completed_streams=4,cancelled_streams=1,
        requests_admitted=115,requests_released=115,arena_owners={},distinct_reused_arenas=addresses,
        gpu_pool_bytes=8*(64<<20),arena_bytes_charged_after_test=0,canary_words_checked_per_release=32,
        cpu_inference_object_linked=False,guest_golden_case_table_linked=False,persistent_launches=1,persistent_ctas=4,gpu_steps_by_worker=gpu_steps,cpu_completed_steps_by_worker=cpu_steps,
        image_sha256=sha(image),config_sha256=sha(a.build/'.config'),entry_audit=audit,
        functional_rates=result['functional_rates'],raw_archive=manifest['archive'],
        guest_mib=manifest['guest_mib'],vcpus=manifest['vcpus'],post_guest_vendor='0x10de')
    record['pass']=record.pop('pass_')
    (report/'l1-tcp-checked.json').write_text(json.dumps(record,indent=2)+'\n')
    print('L1_TCP_INDEPENDENT_CHECK_PASS golden=320 streams=4 cancelled=1 admitted=115 released=115')
if __name__=='__main__':main()
