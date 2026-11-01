// SPDX-License-Identifier: GPL-2.0
/* Guest-only RAM continuity check. The built-in receiver never writes data. */
#include <linux/init.h>
#include <linux/module.h>
#include <linux/memblock.h>
#include <linux/mm.h>
#include <linux/kexec_handover.h>
#include <linux/io.h>
#ifdef MODULE
static bool expect_warm;
module_param(expect_warm, bool, 0400);
#else
static const bool expect_warm = true;
#endif
static int __init verify_init(void)
{
	phys_addr_t start, size;
	unsigned char *p;
	unsigned long i;
	u32 sum = 2166136261U;

	if (!kho_is_enabled() ||
	    !reserve_mem_find_by_name("modelos-image", &start, &size))
		return -ENODEV;
	if (expect_warm && !is_kho_boot()) {
		pr_err("MODELOS_KHO_FAIL expected_warm=1\n");
		return -EINVAL;
	}
	if (size != SZ_2M)
		return -EINVAL;
	p = phys_to_virt(start);
	if (!is_kho_boot())
		for (i = 0; i < size; i++)
			p[i] = (i * 13 + 7) & 255;
	for (i = 0; i < size; i++) {
		if (p[i] != ((i * 13 + 7) & 255)) {
			pr_err("MODELOS_KHO_FAIL offset=%lu\n", i);
			return -EINVAL;
		}
		sum = (sum ^ p[i]) * 16777619U;
	}
	pr_info("MODELOS_KHO_RAM_PASS kho_boot=%d phys=%pa bytes=%pa fnv32=%08x\n",
		is_kho_boot(), &start, &size, sum);
	return 0;
}
module_init(verify_init);
MODULE_DESCRIPTION("Guest-only KHO RAM continuity check");
MODULE_LICENSE("GPL");
