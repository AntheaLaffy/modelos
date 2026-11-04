// SPDX-License-Identifier: MIT
/* Freestanding host ABI glue, not compute arithmetic. The production expert
 * asks only for its default prefetch distance. Static initialization never
 * sleeps or allocates inside a kernel FPU section. */
#include <linux/compiler.h>
#include <linux/atomic.h>
#include <linux/errno.h>
#include <linux/kstrtox.h>
#include <linux/printk.h>
#include <asm/processor.h>

char *mos_strata_getenv(const char *name)
{
	return NULL;
}

int mos_strata_atoi(const char *text)
{
	int value;
	return kstrtoint(text, 10, &value) ? 0 : value;
}

long mos_strata_strtol(const char *text, char **end, int base)
{
	long value;
	/* The pinned production std::atoi emits strtol(text, NULL, 10). */
	if (end || base != 10)
		return 0;
	return kstrtol(text, base, &value) ? 0 : value;
}

int mos_strata_cxa_guard_acquire(unsigned long long *guard)
{
	for (;;) {
		unsigned long long value = smp_load_acquire(guard);
		if (value & 1)
			return 0;
		if (!value && cmpxchg(guard, 0ULL, 256ULL) == 0)
			return 1;
		cpu_relax();
	}
}

void mos_strata_cxa_guard_release(unsigned long long *guard)
{
	smp_store_release(guard, 1ULL);
}

void mos_strata_cxa_guard_abort(unsigned long long *guard)
{
	smp_store_release(guard, 0ULL);
}

void __noreturn mos_strata_ggml_abort(const char *file, int line, const char *format, ...)
{
	panic("Strata production CPU invariant at %s:%d", file, line);
}
