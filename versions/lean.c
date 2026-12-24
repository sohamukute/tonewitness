/* The votes of v9.Collection counted place by place instead of by sorting all hits: the same numbers with a tenth of the memory.
   Keys come sorted by patch and, within one, by falling weight: so the first hit of a patch at a place is its best, and the only one that counts. */
#include <stdint.h>

void votes(const uint32_t *at, const int64_t *first, const int64_t *hits, const int32_t *t, const uint8_t *w, const uint32_t *patch, int64_t keys, uint32_t *last, uint32_t *v)
{
    for (int64_t i = 0; i < keys; i++) {
        const uint32_t *a = at + first[i], id = patch[i];
        for (int64_t j = 0; j < hits[i]; j++) {
            if (j + 16 < hits[i]) __builtin_prefetch(&last[(int64_t)a[j + 16] * 2], 1);
            int64_t p = (int64_t)a[j] * 2 - t[i];
            if (p < 0) p = 0;
            if (last[p] != id) { last[p] = id; v[p] += w[i]; }
        }
    }
}
