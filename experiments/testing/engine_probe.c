/* Test adapter only: compile the unchanged serving engine and its real layout. */
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "qwen.h"

static struct q_model model;
int probe_open(const char *path)
{
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    if (fstat(fd, &st)) { close(fd); return -1; }
    model.base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (model.base == MAP_FAILED) return -1;
    model.h = (const struct q_header *)model.base;
    return 0;
}
void *probe_alloc(unsigned capacity)
{
    struct q_state *s = calloc(1, q_arena_bytes(capacity) + 64);
    if (!s) return NULL;
    s->capacity = capacity;
    memset((char *)s + q_arena_bytes(capacity), 0xa5, 64);
    return s;
}
unsigned long long probe_bytes(unsigned capacity) { return q_arena_bytes(capacity); }
int probe_guard(struct q_state *s)
{
    unsigned char *tail = (void *)((char *)s + q_arena_bytes(s->capacity));
    for (int i = 0; i < 64; i++) if (tail[i] != 0xa5) return 0;
    return 1;
}
void probe_free(void *s) { free(s); }
void probe_begin(struct q_state *s, unsigned token) { q_begin(&model, s, token); }
void probe_layer(struct q_state *s, unsigned layer, unsigned pos) { q_layer(&model, s, layer, pos); }
float *probe_hidden(struct q_state *s) { return s->x; }
unsigned probe_token(struct q_state *s) { return q_logits(&model, s); }
float probe_logit(struct q_state *s) { return s->last_logit; }
