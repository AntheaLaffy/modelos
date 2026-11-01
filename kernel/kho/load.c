// SPDX-License-Identifier: GPL-2.0
/* Producer-guest initramfs utility. Never run this on the Workspace/host. */
#include <fcntl.h>
#include <linux/kexec.h>
#include <linux/reboot.h>
#include <stdio.h>
#include <string.h>
#include <sys/reboot.h>
#include <sys/syscall.h>
#include <unistd.h>
int main(int argc, char **argv)
{
	int fd;
	if (argc != 3 || (fd = open(argv[1], O_RDONLY)) < 0)
		return 1;
	if (syscall(SYS_kexec_file_load, fd, -1, strlen(argv[2]) + 1,
		    argv[2], KEXEC_FILE_NO_INITRAMFS)) {
		perror("kexec_file_load");
		return 1;
	}
	close(fd);
	puts("MODELOS_KHO_EXEC_BEGIN");
	fflush(stdout);
	sync();
	reboot(LINUX_REBOOT_CMD_KEXEC);
	perror("kexec reboot");
	return 1;
}
