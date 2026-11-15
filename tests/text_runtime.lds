/* Diagnostic host loader only; runtime TLS layout matches the role. */
ENTRY(_start)
PHDRS { text PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); tls PT_TLS FLAGS(4); }
SECTIONS {
 . = 0x400000;
 .text : { *(.text .text.*) } :text
 .rodata : { *(.rodata .rodata.*) } :text
 . = ALIGN(4096);
 .data : { *(.data .data.*) } :data
 .got : { *(.got .got.*) } :data
 .init_array : { *(.init_array .init_array.*) } :data
 . = ALIGN(16);
 .tdata : { __tdata_start = .; *(.tdata .tdata.*) __tdata_end = .; } :data :tls
 .tbss : { *(.tbss .tbss.*) . = ALIGN(16); __tls_end = .; } :data :tls
 __tls_alignment = ABSOLUTE(MAX(16,MAX(ALIGNOF(.tdata),ALIGNOF(.tbss))));
 . = __tls_end;
 .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) } :data
 /DISCARD/ : { *(.eh_frame*) *(.comment) *(.note*) }
}
