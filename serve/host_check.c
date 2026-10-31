// SPDX-License-Identifier: MIT
/* The same engine in user space, used only to debug before kernel integration. */
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "qwen.h"

int main(int argc, char **argv)
{
	struct stat st;
	struct q_model m;
	struct q_state *s;
	unsigned int inputs[128], n, budget, pos, i, next = 0;
	int fd;
	if (argc != 2)
		return 2;
	fd = open(argv[1], O_RDONLY);
	if (fd < 0 || fstat(fd, &st))
		return 3;
	m.base = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
	if (m.base == MAP_FAILED)
		return 4;
	m.h = (const struct q_header *)m.base;
	while (scanf("%u %u", &n, &budget) == 2) {
		if (!n || n > 128 || !budget || n + budget > Q_MAX_SEQ)
			return 5;
		for (i = 0; i < n; i++)
			if (scanf("%u", &inputs[i]) != 1 || inputs[i] >= Q_VOCAB)
				return 6;
		s = calloc(1, q_arena_bytes(n + budget));
		if (!s)
			return 7;
		s->capacity = n + budget;
		for (pos = 0; pos < n + budget - 1; pos++) {
			q_begin(&m, s, pos < n ? inputs[pos] : next);
			for (i = 0; i < Q_LAYERS; i++)
				q_layer(&m, s, i, pos);
			if (pos + 1 >= n) {
				next = q_logits(&m, s);
				printf("%u ", next);
				fflush(stdout);
			}
		}
		puts("");
		fflush(stdout);
		free(s);
	}
	munmap((void *)m.base, st.st_size);
	close(fd);
	return 0;
}
