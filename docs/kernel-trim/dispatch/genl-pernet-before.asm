
/workspaces/logs/trim-genl-receive/modelos-serve-rebase-probe-before.elf:     file format elf64-x86-64


Disassembly of section .text:

Disassembly of section .init.text:

ffffffff816b76c0 <genl_pernet_init>:
ffffffff816b76c0:	53                   	push   %rbx
ffffffff816b76c1:	b8 01 00 00 00       	mov    $0x1,%eax
ffffffff816b76c6:	31 d2                	xor    %edx,%edx
ffffffff816b76c8:	be 10 00 00 00       	mov    $0x10,%esi
ffffffff816b76cd:	48 c1 e0 20          	shl    $0x20,%rax
ffffffff816b76d1:	48 89 fb             	mov    %rdi,%rbx
ffffffff816b76d4:	48 83 ec 28          	sub    $0x28,%rsp
ffffffff816b76d8:	48 89 e1             	mov    %rsp,%rcx
ffffffff816b76db:	48 89 04 24          	mov    %rax,(%rsp)
ffffffff816b76df:	48 c7 44 24 08 80 a5 	movq   $0xffffffff8131a580,0x8(%rsp)
ffffffff816b76e6:	31 81 
ffffffff816b76e8:	48 c7 44 24 10 00 a5 	movq   $0xffffffff8131a500,0x10(%rsp)
ffffffff816b76ef:	31 81 
ffffffff816b76f1:	48 c7 44 24 18 80 a4 	movq   $0xffffffff8131a480,0x18(%rsp)
ffffffff816b76f8:	31 81 
ffffffff816b76fa:	48 c7 44 24 20 00 a6 	movq   $0xffffffff8131a600,0x20(%rsp)
ffffffff816b7701:	31 81 
ffffffff816b7703:	e8 28 1f c6 ff       	call   ffffffff81319630 <__netlink_kernel_create>
ffffffff816b7708:	48 89 83 08 01 00 00 	mov    %rax,0x108(%rbx)
ffffffff816b770f:	48 85 c0             	test   %rax,%rax
ffffffff816b7712:	75 0c                	jne    ffffffff816b7720 <genl_pernet_init+0x60>
ffffffff816b7714:	48 c7 c7 24 5f 42 81 	mov    $0xffffffff81425f24,%rdi
ffffffff816b771b:	e8 10 9b b4 ff       	call   ffffffff81201230 <panic>
ffffffff816b7720:	48 83 c4 28          	add    $0x28,%rsp
ffffffff816b7724:	31 c0                	xor    %eax,%eax
ffffffff816b7726:	5b                   	pop    %rbx
ffffffff816b7727:	c3                   	ret

Disassembly of section .altinstr_aux:

Disassembly of section .altinstr_replacement:
