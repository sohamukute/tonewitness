/* v8.py's counter. A track is a table of bits: rows are steps of pitch, bits are slots of time, set where the track has a peak or
   nearly has one. For one edit (a speed and a shift in pitch) each peak of the query points at a row and a slot. The rows, shifted
   to line up, are added with bit-sliced counters: one instruction adds for 256 starts of the track at once.

   Only every second slot is tried as a start: a hit may be a slot off anyway. So a row is stored as two halves, its even and its odd slots.
   How surprising a count is if peaks meet only by chance (Poisson, in nats) decides which edits are worth counting on.

   gcc -O3 -march=native -shared -fPIC -o v8.so v8.c -lm */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define PLANES 10                       /* counts up to 1023 */
#define WORDS 1024                      /* most words of starts */

typedef __m256i V;
#define LOAD(p) _mm256_loadu_si256((const V *)(p))
#define AND _mm256_and_si256
#define OR _mm256_or_si256
#define XOR _mm256_xor_si256
#define ADD3(high, low, a, b, c) { V u_ = XOR(a, b), v_ = c; high = OR(AND(a, b), AND(u_, v_)); low = XOR(u_, v_); }

/* c += 1 for every start at which a row has its bit, for up to 7 rows. top: planes that can be in use afterwards */
static void add7(V *c, int64_t vecs, int top, const uint64_t **at, const int *by)
{
    __m128i r[7], l[7];
    for (int j = 0; j < 7; j++) { r[j] = _mm_cvtsi32_si128(by[j]); l[j] = _mm_cvtsi32_si128(64 - by[j]); }
    for (int64_t v = 0; v < vecs; v++) {
        V x[7], a, b, d, one, two, four, h1, h2, h3, k, *p = c + v * PLANES;
        for (int j = 0; j < 7; j++) x[j] = OR(_mm256_srl_epi64(LOAD(at[j] + 4 * v), r[j]), _mm256_sll_epi64(LOAD(at[j] + 4 * v + 1), l[j]));
        ADD3(h1, a, x[0], x[1], x[2]);
        ADD3(h2, b, x[3], x[4], x[5]);
        ADD3(h3, one, a, b, x[6]);
        ADD3(four, two, h1, h2, h3);
        d = p[0]; p[0] = XOR(d, one); k = AND(d, one);
        ADD3(d, p[1], p[1], two, k);
        ADD3(k, p[2], p[2], four, d);
        for (int q = 3; q < top; q++) { d = p[q]; p[q] = XOR(d, k); k = AND(d, k); }
    }
}

/* The highest count, and in left the starts that have it. */
static int highest(const V *c, int64_t vecs, int top, V *left)
{
    int most = 0;
    V next[WORDS / 4];
    memset(left, 255, vecs * sizeof(V));
    for (int p = top - 1; p >= 0; p--) {
        V any = _mm256_setzero_si256();
        for (int64_t v = 0; v < vecs; v++) { next[v] = AND(left[v], c[v * PLANES + p]); any = OR(any, next[v]); }
        if (!_mm256_testz_si256(any, any)) { memcpy(left, next, vecs * sizeof(V)); most |= 1 << p; }
    }
    return most;
}

static float nats(float count, float mean)
{
    return count > mean ? count * logf(count / mean) - count + mean : 0;
}

/* map: tracks x rows x 2 halves x words, bits; the last words are empty. share: tracks x rows, how much of the track a row fills.
   The query's n peaks come in runs; run g ends at end[g], and only edits whose best start is then at least pass[g] nats go on.
   row, slot: edits x n; row -1 is no peak. best: tracks x kinds, nats of the highest count. what: the edit and the start that have it.
   worked: how many peaks were counted in all. */
void scan(const uint64_t *map, const float *share, int64_t tracks, int64_t rows, int64_t words, int64_t starts, int64_t n,
          int64_t runs, const int32_t *end, const float *pass, int64_t edits, const int32_t *row, const int32_t *slot,
          const int32_t *kind, int64_t kinds, float *best, int32_t *what, int64_t *worked)
{
    static const uint64_t none[WORDS + 8];
    int64_t vecs = starts / 4;
    V c[vecs * PLANES], left[vecs];
    for (int64_t r = 0; r < tracks; r++) {
        const uint64_t *m = map + r * rows * 2 * words;
        const float *fill = share + r * rows;
        for (int64_t k = 0; k < kinds; k++) best[r * kinds + k] = -1;
        for (int64_t e = 0; e < edits; e++) {
            const int32_t *R = row + e * n, *S = slot + e * n;
            float mean = 1e-3f, z = 0, *b = best + r * kinds + kind[e];
            int64_t i = 0;
            int top = 0;
            memset(c, 0, sizeof c);
            for (int64_t g = 0; g < runs; g++) {
                for (; i < end[g]; i += 7) {
                    const uint64_t *at[7];
                    int by[7];
                    for (int j = 0; j < 7; j++) {
                        int in = i + j < end[g] && R[i + j] >= 0, s = S[i + j] >> 1;
                        at[j] = in ? m + (R[i + j] * 2 + (S[i + j] & 1)) * words + s / 64 : none;
                        by[j] = in ? s % 64 : 0;
                        if (in) mean += fill[R[i + j]];
                    }
                    while ((1 << top) <= i + 7) top++;
                    add7(c, vecs, top < 3 ? 3 : top, at, by);
                }
                i = end[g];
                z = nats(highest(c, vecs, top, left), mean);
                if (z < pass[g]) break;
            }
            *worked += i;
            if (i == n && z > *b) {
                const uint64_t *x = (const uint64_t *)left;
                int64_t w = 0;
                while (!x[w]) w++;
                *b = z;
                what[(r * kinds + kind[e]) * 2] = e;
                what[(r * kinds + kind[e]) * 2 + 1] = 2 * (w * 64 + __builtin_ctzll(x[w]));
            }
        }
    }
}

/* Sets a peak's cell and the cells around it. row, slot: the track's n peaks. */
void draw(uint64_t *map, int64_t rows, int64_t words, int64_t n, const int32_t *row, const int32_t *slot)
{
    for (int64_t i = 0; i < n; i++)
        for (int r = row[i] - 1; r <= row[i] + 1; r++)
            for (int s = slot[i] - 1; r >= 0 && r < rows && s <= slot[i] + 1; s++) map[(r * 2 + (s & 1)) * words + s / 128] |= 1ULL << (s / 2 % 64);
}
