
/workspaces/build/modelos-serve-rebase-probe/vmlinux:     file format elf64-x86-64


Disassembly of section .text:

Disassembly of section .init.text:

ffffffff816b76c0 <genl_pernet_init>:
ffffffff816b76c0:	53                   	push   %rbx
ffffffff816b76c1:	31 c9                	xor    %ecx,%ecx
ffffffff816b76c3:	31 d2                	xor    %edx,%edx
ffffffff816b76c5:	be 10 00 00 00       	mov    $0x10,%esi
ffffffff816b76ca:	48 89 fb             	mov    %rdi,%rbx
ffffffff816b76cd:	e8 4e 1f c6 ff       	call   ffffffff81319620 <__netlink_kernel_create>
ffffffff816b76d2:	48 89 83 08 01 00 00 	mov    %rax,0x108(%rbx)
ffffffff816b76d9:	48 85 c0             	test   %rax,%rax
ffffffff816b76dc:	75 0c                	jne    ffffffff816b76ea <genl_pernet_init+0x2a>
ffffffff816b76de:	48 c7 c7 24 5f 42 81 	mov    $0xffffffff81425f24,%rdi
ffffffff816b76e5:	e8 46 9b b4 ff       	call   ffffffff81201230 <panic>
ffffffff816b76ea:	31 c0                	xor    %eax,%eax
ffffffff816b76ec:	5b                   	pop    %rbx
ffffffff816b76ed:	c3                   	ret

Disassembly of section .altinstr_aux:

Disassembly of section .altinstr_replacement:
