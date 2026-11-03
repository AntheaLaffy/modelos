#!/usr/bin/env python3
"""Final ELF symbols plus selected compilation-unit input (not resident LOC)."""
import argparse,concurrent.futures,hashlib,json,os,re,shlex,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('profile');p.add_argument('--preprocess',action='store_true');a=p.parse_args()
src=Path(os.environ.get('LINUX_SRC','/workspaces/src/linux')).resolve();out=Path(os.environ.get('BUILD_ROOT','/workspaces/build'))/a.profile
elf=out/'vmlinux';raw=subprocess.check_output(['nm','-S','--defined-only',str(elf)],text=True)
syms=[]
for line in raw.splitlines():
 f=line.split()
 if len(f)==4:syms.append((f[3],f[2],int(f[1],16)))
families={
 'user_only_helpers':r'^(?:check_mm|cleanup_lazy_tlbs|may_access_mm|complete_vfork_done|wait_for_vfork_done|copy_oom_score_adj|copy_clone_args_from_user|clone3_args_valid|check_unshare_flags|unshare_fs|disable_TSC|enable_TSC|get_tsc_mode|set_tsc_mode|set_cpuid_faulting|disable_cpuid|enable_cpuid|get_cpuid_mode|set_cpuid_mode|arch_setup_new_exec)$',
 'user_fpu_syscall_inspection':r'^(?:collect_syscall|task_current_syscall|fpu__clear_user_states|fpu_flush_thread|switch_fpu_return|fpregs_lock_and_load|flush_thread)$',
 'user_identity_queues_helpers':r'^(?:alloc_uid$|free_uid$|prepare_creds$|prepare_kernel_cred$|commit_creds$|inc_rlimit.*ucounts$|dec_rlimit.*ucounts$|__send_signal|sigqueue_alloc$|__sigqueue_free$|unwind_user|memdup_user|vmemdup_user|strndup_user|vmalloc_user|vmalloc_32_user|call_usermodehelper|__usermodehelper|uid_cache_init$|user_namespace_sysctl_init$|init_user_buckets$|signals_init$)',

 'user_copy':r'^(?:__get_user_|__put_user_|_copy_from_user|_copy_to_user|copy_from_user|copy_to_user|strncpy_from_user|strnlen_user|kstrto.*_from_user|bitmap_parse.*_user|__kfifo_(?:from|to)_user)',
 'user_frame_and_groups':r'^(?:start_thread$|user_mode_thread$|kill_pgrp$|__kill_pgrp_info$|kill_orphaned_pgrp$|is_current_pgrp_orphaned$|put_timespec64$|get_timespec64$|nanosleep_copyout$)',
 'user_syscall_object':r'^(?:overflowuid$|overflowgid$|fs_overflowuid$|fs_overflowgid$|.*init_overflow_sysctl|do_sysinfo$|do_sys_times$|do_getpgid$|do_prlimit$|prctl_(?:set_mm|get_tid_address|set_vma|get_auxv|get_thp_disable|set_thp_disable)$)',
 'network_user_frontend':r'^(?:socket_file_ops$|sock_(?:mmap|read_iter|write_iter|splice_read|ioctl|alloc_file|map_fd|wake_async|gettstamp)$|sk_(?:ioctl|send_sigurg|get_filter|attach_filter|reuseport_attach_filter)$|(?:inet|tcp|udp|raw|ip|netlink)_getsockopt$|(?:tcp_mmap|tcp_poll|udp_poll|datagram_poll|datagram_poll_queue|tcp_splice_read|inet_splice_eof)$|netlink_(?:sendmsg|recvmsg|setsockopt)$|__scm_send$|scm_(?:detach_fds|recv_unix)$|mm_account_pinned_pages$|msg_zerocopy_|iov_iter_init$|iov_iter_extract_user_pages$|import_(?:ubuf|iovec)$|csum_and_copy_(?:from|to)_user$|move_addr_to_user$|get_user_ifreq$|compat_sock_ioctl$)',
 'syscall_abi':r'^(?:__x64_sys_|__ia32_sys_|__se_sys_|__do_sys_|sys_call_table$|entry_SYSCALL|do_syscall_)',
 'exec':r'^(?:kernel_execve|do_execve|bprm_execve|search_binary_handler|load_elf|begin_new_exec)',
 'user_mm':r'^(?:do_mmap|vm_mmap|do_brk|handle_mm_fault|do_user_addr_fault|do_anonymous_page|do_wp_page|wp_page_copy|do_swap_page|copy_page_range|exit_mmap|unmap_vmas|dup_mmap|dup_mm|copy_mm|anon_vma_|folio_add_anon_rmap|page_add_anon_rmap)',
 'user_signal_ptrace':r'^(?:get_signal$|arch_do_signal|setup_rt_frame|do_signal_stop|ptrace_request|arch_ptrace|ptrace_notify|do_notify_parent|do_group_exit)',
 'user_return':r'^(?:swapgs_restore_regs_and_return_to_usermode|irqentry_exit_to_user_mode|exit_to_user_mode|syscall_exit_to_user_mode|exc_debug_user)',
 'user_vma_diagnostics':r'^(?:vmaflag_names|dump_vma)(?:[.]|$)',
 'user_netlink_registration':r'^(?:netlink_create|netlink_family_ops|netlink_add_usersock_entry)(?:[.]|$)',
 'generic_netlink_user_queries':r'^(?:ctrl_(?:getfamily|dumpfamily|dumppolicy(?:_start|_done|_prep|_put_op)?|policy_family|policy_policy)|genl_ctrl_ops)(?:[.]|$)',
 'bus_driver_sysfs_controls':r'^(?:bind_store|unbind_store|drivers_(?:probe_store|autoprobe_show|autoprobe_store)|(?:driver|bus)_attr_(?:bind|unbind|drivers_probe|drivers_autoprobe)|(?:drv|bus)_attr_(?:show|store)|(?:driver|bus)_sysfs_ops|add_bind_files|remove_bind_files|add_probe_files|remove_probe_files)(?:[.]|$)',
 'device_class_sysfs_dispatch':r'^(?:(?:dev|class)_attr_(?:show|store)|(?:dev|class)_sysfs_ops)(?:[.]|$)',
 'generic_netlink_user_receive':r'^(?:genl_(?:rcv(?:_msg)?|family_rcv_msg.*|dumpit(?:_info_(?:alloc|free))?|start|done|header_check|bind|unbind|release|sk_priv_free_by_sock|op_lock|op_unlock|get_cmd(?:_full|_small|_split|_both)?))(?:[.]|$)',
 'rtnetlink_user_entry':r'^(?:rtnl_(?:newlink|dellink|getlink|setlink)|rtnetlink_(?:rcv(?:_msg)?|bind))(?:[.]|$)',
 'user_genl_families':r'^(?:netdev_(?:nl_|genl_)|tcp_metrics_nl_|tcp_metrics_(?:fill_info|dump_info)(?:[.]|$)|__parse_nl_addr(?:[.]|$)|parse_nl_(?:addr|saddr)(?:[.]|$))',
 'virtio_user_queue_stats':r'^(?:virtnet_(?:stat_ops|get_queue_stats_rx|get_queue_stats_tx|get_base_stats)|netdev_stat_queue_sum)(?:[.]|$)',
 'acpi_user_events':r'^(?:acpi_bus_generate_netlink_event|acpi_event_genetlink_init|acpi_event_init|acpi_event_genl_family|acpi_event_mcgrps|acpi_event_seqnum|acpi_thermal_zone_device_hot)(?:[.]|$)',
 'generic_netlink_framework':r'^(?:genl_|genlmsg_|__genl_|netlink_policy_dump_|ctrl_fill_info(?:[.]|$)|ctrl_fill_mcgrp_info(?:[.]|$)|ctrl_build_(?:family|mcgrp)_msg(?:[.]|$))',
 'raw_netlink_user_dump':r'^(?:netlink_(?:ack|ack_tlv_len|ack_tlv_fill|dump|dump_done|rcv_skb)|__netlink_dump_start|nlmsg_check_in_payload)(?:[.]|$)',
 'user_socket_diagnostics':r'^(?:sock_diag_|__sock_diag_cmd|diag_net_(?:init|exit|ops)(?:[.]|$)|inet_rcv_compat(?:[.]|$))',
 'bus_device_user_attributes':r'^(?:(?:new_id|remove_id|driver_override)_(?:show|store)|driver_attr_(?:new_id|remove_id)|pci_drv_(?:attrs|group|groups)|driver_override_dev_(?:attrs|group)|dev_attr_driver_override|platform_dev_(?:attrs|attrs_visible|group|groups))(?:[.]|$)',
 'generic_kobject_sysfs_dispatch':r'^(?:kobj_attr_(?:show|store)|kobj_sysfs_ops)(?:[.]|$)',
 'userspace_kobject_events':r'^(?:kobject_uevent.*|add_uevent_var|uevent_.*|kobject_actions|device_uevent_ops|bus_uevent_(?:ops|filter)|dev_(?:uevent(?:_filter|_name)?|driver_uevent)|(?:pci|platform|virtio|cpu|netdev|power_supply)_uevent|pci_uevent_ers|container_device_online|acpi_device_add_finalize|(?:__)?acpi_device_uevent(?:_modalias)?)(?:[.]|$)',
 'thermal_user_sysfs_and_thresholds':r'^(?:thermal_(?:zone_(?:create|destroy)_device_groups|cooling_device_(?:setup_sysfs|destroy_sysfs|stats_reinit)|build_list_of_policies|thresholds_.*)|__thermal_thresholds_.*|thermal_threshold_find_boundaries|trip_point_(?:show|.*_show|.*_store)|weight_(?:show|store)|(?:sustainable_power|integral_cutoff|slope|offset|k_po|k_pu|k_i|k_d)_(?:show|store))(?:[.]|$)',
 'thermal_user_netlink':r'^(?:__thermal_genl_|thermal_genl_|thermal_netlink_)',
 'user_netlink_socket_addressing':r'^(?:netlink_(?:bind|connect|getname|autobind|allowed|realloc_groups|undo_bind|ioctl))(?:[.]|$)',
 'user_uevent_input':r'^(?:kobject_synth_uevent|kobject_action_type|kobject_action_args|action_arg_word_end|uevent_net_rcv|uevent_net_rcv_skb|uevent_net_broadcast|uevent_show|uevent_store|bus_uevent_store|(?:dev|driver|bus)_attr_uevent)(?:[.]|$)',
 'vfs_pointer_formatters':r'^(?:file_dentry_name|dentry_name)(?:[.]|$)',
 'vfs':r'^(?:vfs_|filemap_|do_filp_open|path_openat|alloc_empty_file|d_alloc|alloc_inode|do_mkdir|do_mount|do_new_mount|shmem_|mnt_|pidfs_)',
 'module_loader':r'^(?:load_module|do_init_module|finit_module|layout_and_allocate|init_module_from_file)',
 'nvidia_user':r'^(?:nvidia_(?:unlocked_ioctl|ioctl|mmap|open|close|poll|fops)|nv_register_chrdev|nv_caps_|nv_cap_drv_|uvm_fops)',
}
result={'profile':a.profile,'bzImage_bytes':(out/'arch/x86/boot/bzImage').stat().st_size,'vmlinux_bytes':elf.stat().st_size,'sha256':hashlib.sha256(elf.read_bytes()).hexdigest(),'config_sha256':hashlib.sha256((out/'.config').read_bytes()).hexdigest(),'defined_sized_symbols':len(syms),'text_symbols':sum(t.lower()=='t' for n,t,z in syms),'families':{k:[n for n,t,z in syms if re.search(v,n)] for k,v in families.items()}}
sections=subprocess.check_output(['size','-B',str(elf)],text=True).splitlines()[-1].split();result['sections']=dict(zip(['text','data','bss'],map(int,sections[:3])))
selected={};objects=set()
archives=list(out.glob('*/built-in.a'))+list(out.glob('arch/*/built-in.a'))+list(out.glob('lib/lib.a'))+list(out.glob('arch/*/lib/lib.a'))
for ar in archives:
 for member in subprocess.check_output(['ar','t',str(ar)],text=True).splitlines():
  obj=Path(member);obj=obj if obj.is_absolute() else ar.parent/obj
  obj=obj.resolve()
  if obj in objects:continue
  objects.add(obj);cmd=obj.with_name('.'+obj.name+'.cmd')
  if not cmd.exists():continue
  t=cmd.read_text();m=re.search(r'^source_.*?\s*:=\s*(.+)$',t,re.M)
  if not m:continue
  source=Path(m[1]);source=source if source.is_absolute() else src/source
  if source.exists() and source.suffix in ('.c','.S','.rs'):selected[source.resolve()]=cmd
result['selected_input_files']=len(selected);result['selected_input_full_lines']=sum(len(f.read_bytes().splitlines()) for f in selected)
if a.preprocess:
 def active(item):
  source,cmd=item
  if source.suffix=='.rs':return (str(source),len(source.read_bytes().splitlines()),'rust-full')
  t=cmd.read_text();m=re.search(r'^(?:saved)?cmd_.*?\s*:=\s*(.*)$',t,re.M)
  if not m:return (str(source),0,'missing-command')
  args=shlex.split(m[1].split(';',1)[0]);clean=[];skip=False
  for arg in args:
   if skip:skip=False;continue
   if arg=='-o':skip=True;continue
   if arg.startswith('-Wp,-M') or arg in ('-c','-MMD','-MD'):continue
   clean.append(arg)
  clean+=['-E','-o','-']
  proc=subprocess.run(clean,cwd=out,text=True,capture_output=True)
  if proc.returncode:return (str(source),0,proc.stderr[-350:])
  file=None;line=0;used=set()
  for row in proc.stdout.splitlines():
   mark=re.match(r'#\s+(\d+)\s+"([^"]+)"',row)
   if mark:
    line=int(mark[1]);f=Path(mark[2]);file=f.resolve() if f.is_absolute() else (out/f).resolve();continue
   if file==source and row.strip():used.add(line)
   line+=1
  return (str(source),len(used),'ok')
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(active,selected.items()))
 result['active_main_source_lines']=sum(n for f,n,s in rows)
 result['active_main_source_errors']=[(f,s) for f,n,s in rows if s not in ('ok','rust-full')]
 result['active_main_source_definition']='Unique nonblank preprocessor line positions in selected main C/asm files; excludes headers. Includes code later discarded at link; Rust counted as full input.'
 result['active_main_source_files']=rows
print(json.dumps(result,indent=2))

