#!/usr/bin/env python3
"""Workspace tokenizer/gateway and acceptance tests; nothing here runs in guest."""
import argparse
import os
import hashlib
import re
import subprocess
import concurrent.futures
import json
from pathlib import Path
import socket
import struct
import time

ROOT = Path('/workspaces/repository')
BUILD = Path(os.environ.get('SERVE_BUILD','/workspaces/build/serve'))
KERNEL = Path(os.environ.get('SERVE_KERNEL',str(BUILD/'kernel')))
BOOT_LOG = Path(os.environ.get('SERVE_BOOT_LOG','/workspaces/logs/serve/boot.log'))
RESULTS = Path(os.environ.get('SERVE_RESULTS',str(ROOT/'docs/minimal-serve/results.json')))
MAGIC = 0x31534f4d
HEADER = struct.Struct('<4I')


def read_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count-len(data))
        if not part:
            raise EOFError('server closed before complete frame')
        data.extend(part)
    return bytes(data)


def connect():
    vm = json.loads((BUILD/'vm.json').read_text())
    sock = socket.create_connection((vm['host'],vm['port']), timeout=300)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def receive(sock):
    magic, op, request_id, arg = HEADER.unpack(read_exact(sock,16))
    assert magic == MAGIC
    return op, request_id, arg


def stats():
    with connect() as sock:
        sock.sendall(HEADER.pack(MAGIC,3,0,0))
        op, _, active = receive(sock)
        assert op == 18
        live, arena_bytes, admitted, released, peak, users, *steps = struct.unpack('<10Q',read_exact(sock,80))
    return dict(active=active,live=live,arena_bytes=arena_bytes,admitted=admitted,
                released=released,peak_active=peak,userspace_tasks=users,worker_steps=steps)


def drained():
    for _ in range(200):
        result=stats()
        if result['active']==result['live']==result['arena_bytes']==0 and result['admitted']==result['released']:
            assert result['userspace_tasks']==0
            return result
        time.sleep(.05)
    raise AssertionError(('request state not reclaimed',result))


def generate(ids, budget, request_id, cancel_after=None):
    output=[]
    first=None
    start=time.monotonic()
    with connect() as sock:
        sock.sendall(HEADER.pack(MAGIC,1,request_id,len(ids))+struct.pack('<I',budget)+struct.pack('<'+'I'*len(ids),*ids))
        while True:
            op,rid,arg=receive(sock)
            assert rid==request_id
            if op==16:
                first=first or time.monotonic()
                output.append(arg)
                if cancel_after and len(output)==cancel_after:
                    sock.sendall(HEADER.pack(MAGIC,2,request_id,0))
            elif op==17:
                break
            elif op==19:
                raise RuntimeError(('admission error',arg))
            else:
                raise RuntimeError(('unexpected response',op))
    return dict(output_ids=output,reason=arg,seconds=time.monotonic()-start,
                first_token_seconds=None if first is None else first-start)


def stop_vm():
    vm=json.loads((BUILD/'vm.json').read_text())
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(10)
        sock.connect(vm['qmp'])
        stream=sock.makefile('rwb',buffering=0)
        json.loads(stream.readline())
        for command in ('qmp_capabilities','quit'):
            stream.write((json.dumps({'execute':command})+'\n').encode())
            while True:
                reply=json.loads(stream.readline())
                if 'error' in reply:
                    raise RuntimeError(reply)
                if 'return' in reply:
                    break


def wait_ready():
    for _ in range(300):
        try:
            result=stats()
            assert result['userspace_tasks']==0
            return result
        except (OSError,EOFError,FileNotFoundError):
            log=BOOT_LOG.read_text(errors='replace')
            if 'Kernel panic' in log or 'QEMU_EXIT=' in log:
                raise RuntimeError(log[-6000:])
            time.sleep(1)
    raise TimeoutError('kernel TCP server did not become ready')


def gpu_drain():
    """Stop admissions, fence all GPU work and free the held RM client."""
    with connect() as sock:
        sock.sendall(HEADER.pack(MAGIC,4,9001,0))
        reply=receive(sock)
        assert reply==(17,9001,0),reply
    print('GPU_DRAIN_PASS',flush=True)


def run_tests():
    from transformers import AutoTokenizer
    reference=json.loads((ROOT/'docs/minimal-serve/reference.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained('/workspaces/models/qwen3-0.6b/hf')
    for case in reference['cases']:
        ids=tokenizer.apply_chat_template([{'role':'user','content':case['prompt']}],tokenize=True,
                                         add_generation_prompt=True,enable_thinking=False)
        assert ids==case['input_ids']
    results={'model_revision':reference['revision'],'initial':wait_ready()}
    print('KERNEL_READY',json.dumps(results['initial']),flush=True)
    try:
        correctness=[]
        for i,case in enumerate(reference['cases']):
            run=generate(case['input_ids'],64,i+1)
            assert run['reason']==0 and run['output_ids']==case['output_ids'],(i,run)
            correctness.append(run)
            print('TOKEN_EQUAL',i+1,64,run['seconds'],flush=True)
        results['correctness']=correctness
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(generate,c['input_ids'],64,101+i,4 if i==4 else None)
                     for i,c in enumerate(reference['cases'])]
            parallel_runs=[f.result() for f in futures]
        for i,run in enumerate(parallel_runs):
            expected=reference['cases'][i]['output_ids']
            if i==4:
                assert run['reason']==1 and 4<=len(run['output_ids'])<64
                assert run['output_ids']==expected[:len(run['output_ids'])]
            else:
                assert run['reason']==0 and run['output_ids']==expected
        results['concurrent_and_cancel']=parallel_runs
        results['after_concurrent']=drained()
        assert results['after_concurrent']['peak_active']>=5
        print('CONCURRENT_AND_CANCEL_PASS',json.dumps(results['after_concurrent']),flush=True)
        smoke=reference['smoke']
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(generate,smoke['input_ids'],1,1000+i) for i in range(100)]
            for i,future in enumerate(futures):
                run=future.result()
                assert run['reason']==0 and run['output_ids']==smoke['output_ids'],(i,run)
        results['after_100']=drained()
        print('ARENA_100_PASS',json.dumps(results['after_100']),flush=True)
        with connect() as sock:
            sock.sendall(HEADER.pack(MAGIC,1,9000,1)+struct.pack('<II',0,smoke['input_ids'][0]))
            assert receive(sock)==(19,9000,22)
        results['budget_zero_rejected']=True
        rates=[]
        for count in (1,4):
            started=time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
                futures=[pool.submit(generate,reference['cases'][i]['input_ids'],64,2000+10*count+i) for i in range(count)]
                runs=[f.result() for f in futures]
            elapsed=time.monotonic()-started
            for i,run in enumerate(runs):
                assert run['reason']==0 and run['output_ids']==reference['cases'][i]['output_ids']
            rate=dict(streams=count,tokens=64*count,seconds=elapsed,tokens_per_second=64*count/elapsed,
                      timing='end-to-end, includes prefill and TCP, excludes tokenization and boot')
            rates.append(rate)
            print('FUNCTIONAL_RATE',json.dumps(rate),flush=True)
        results['functional_rates']=rates
        results['final']=drained()
        assert all(x>0 for x in results['final']['worker_steps'])
        boot=BOOT_LOG.read_text()
        assert 'SERVE_USER_ENTRY compiled_out=1 no_initramfs=1' in boot
        for cpu in range(4):
            assert f'SERVE_WORKER cpu={cpu} actual_cpu={cpu} cpl=0 mm=none' in boot
        assert '-initrd' not in boot.splitlines()[0]
        assert 'Kernel panic' not in boot and 'Run /init' not in boot
        config=(KERNEL/'.config').read_text()
        for option in ('BLK_DEV_INITRD','BINFMT_ELF','BINFMT_SCRIPT','IA32_EMULATION',
                       'X86_X32_ABI','X86_VSYSCALL_EMULATION'):
            # Kconfig omits symbols whose dependencies are false. Missing is n.
            assert not re.search(rf'^CONFIG_{option}=[ym]$', config, re.M), option
        assert 'CONFIG_MODELOS_KERNEL_ONLY=y' in config
        symbols=subprocess.check_output(['nm',str(KERNEL/'vmlinux')],text=True)
        forbidden=r'(__x64_sys_|__ia32_sys_|entry_SYSCALL|x64_sys_call|sys_call_table|do_syscall_64|kernel_execve|do_execveat_common|bprm_execve|exit_to_user_mode|swapgs_restore_regs_and_return_to_usermode|do_mmap|handle_mm_fault|start_thread|user_mode_thread)'
        remaining=[line for line in symbols.splitlines() if re.search(forbidden,line)]
        assert not remaining, remaining
        vm=json.loads((BUILD/'vm.json').read_text())
        results['binary_checks']={'forbidden_user_entry_symbols':remaining,
                                 'config_sha256':hashlib.sha256(config.encode()).hexdigest(),
                                 'bzImage_bytes':(KERNEL/'arch/x86/boot/bzImage').stat().st_size,
                                 'vmlinux_bytes':(KERNEL/'vmlinux').stat().st_size,
                                 'image_sha256':vm['image_sha256']}
        results['ring0_no_userspace']=True
        results['pass']=True
        print('S5_ALL_PASS',json.dumps(results['final']),flush=True)
    except BaseException as exc:
        results['pass']=False
        results['error']=repr(exc)
        raise
    finally:
        RESULTS.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--prompt')
    parser.add_argument('--budget',type=int,default=64)
    parser.add_argument('--stop',action='store_true')
    parser.add_argument('--gpu-drain',action='store_true')
    args=parser.parse_args()
    if args.gpu_drain:
        gpu_drain()
    elif args.stop:
        stop_vm()
    elif args.test:
        run_tests()
    elif args.prompt:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained('/workspaces/models/qwen3-0.6b/hf')
        ids=tokenizer.apply_chat_template([{'role':'user','content':args.prompt}],tokenize=True,
                                         add_generation_prompt=True,enable_thinking=False)
        result=generate(ids,args.budget,8000)
        print(tokenizer.decode(result['output_ids']))
        print(json.dumps(result))
    else:
        print(json.dumps(stats(),indent=2))
