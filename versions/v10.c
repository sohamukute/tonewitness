/* v10.py's search: how well does every place of a song explain a recording, if each band has one free number?
   For each band the inverse Fourier transform of (recording x song) gives the correlation at all places at once. 8192 numbers are 8 interleaved rows of
   1024: those go through one transform side by side, then the 8 rows are joined.

   gcc -O3 -march=native -shared -fPIC -o v10.so v10.c -lm */
#include "v9.c"
#include <math.h>

#define M 1024
#define ALL (8 * M)
typedef struct { F r, i; } Z;

static float turn1[5][M / 4][6];                                              /* for each pass and p: the three turns, real and imaginary */
static Z join[M];                                                             /* place s, row k: a turn by k s / 8192 */

static Z set(float r, float i) { return (Z){_mm256_set1_ps(r), _mm256_set1_ps(i)}; }
static inline Z add(Z a, Z b) { return (Z){_mm256_add_ps(a.r, b.r), _mm256_add_ps(a.i, b.i)}; }
static inline Z sub(Z a, Z b) { return (Z){_mm256_sub_ps(a.r, b.r), _mm256_sub_ps(a.i, b.i)}; }
static inline Z mul(Z a, Z b) { return (Z){_mm256_fmsub_ps(a.r, b.r, _mm256_mul_ps(a.i, b.i)), _mm256_fmadd_ps(a.r, b.i, _mm256_mul_ps(a.i, b.r))}; }
static inline Z quarter(Z a) { return (Z){_mm256_sub_ps(_mm256_setzero_ps(), a.i), a.r}; }                                     /* times i */

__attribute__((constructor)) static void tables(void)
{
    for (int pass = 0, n = M; n > 1; pass++, n /= 4)
        for (int p = 0; p < n / 4; p++)
            for (int j = 0; j < 3; j++) turn1[pass][p][2 * j] = cos(2 * M_PI * p * (j + 1) / n), turn1[pass][p][2 * j + 1] = sin(2 * M_PI * p * (j + 1) / n);
    for (int s = 0; s < M; s++) {
        float r[8], i[8];
        for (int k = 0; k < 8; k++) r[k] = cos(2 * M_PI * k * s / ALL), i[k] = sin(2 * M_PI * k * s / ALL);
        join[s] = (Z){_mm256_loadu_ps(r), _mm256_loadu_ps(i)};
    }
}

/* 1024 numbers for 8 rows side by side, sorted as they go (Stockham): from x to y and back, five times; the result is in y */
static void rows(Z *x, Z *y)
{
    for (int pass = 0, n = M, s = 1; n > 1; pass++, n /= 4, s *= 4) {
        int q = n / 4;
        for (int p = 0; p < q; p++) {
            const float *t = turn1[pass][p];
            Z t1 = set(t[0], t[1]), t2 = set(t[2], t[3]), t3 = set(t[4], t[5]);
            for (int k = 0; k < s; k++) {
                Z a = x[k + s * p], b = x[k + s * (p + q)], c = x[k + s * (p + 2 * q)], d = x[k + s * (p + 3 * q)], e = add(a, c), f = sub(a, c), g = add(b, d), h = quarter(sub(b, d));
                y[k + s * 4 * p] = add(e, g);
                y[k + s * (4 * p + 1)] = mul(t1, add(f, h));
                y[k + s * (4 * p + 2)] = mul(t2, sub(e, g));
                y[k + s * (4 * p + 3)] = mul(t3, sub(f, h));
            }
        }
        Z *z = x; x = y; y = z;
    }
}

static inline void transpose(F *a)
{
    F t[8], u[8];
    for (int j = 0; j < 4; j++) t[2 * j] = _mm256_unpacklo_ps(a[2 * j], a[2 * j + 1]), t[2 * j + 1] = _mm256_unpackhi_ps(a[2 * j], a[2 * j + 1]);
    for (int j = 0; j < 2; j++) {
        u[4 * j] = _mm256_shuffle_ps(t[4 * j], t[4 * j + 2], 0x44), u[4 * j + 1] = _mm256_shuffle_ps(t[4 * j], t[4 * j + 2], 0xee);
        u[4 * j + 2] = _mm256_shuffle_ps(t[4 * j + 1], t[4 * j + 3], 0x44), u[4 * j + 3] = _mm256_shuffle_ps(t[4 * j + 1], t[4 * j + 3], 0xee);
    }
    for (int j = 0; j < 4; j++) a[j] = _mm256_permute2f128_ps(u[j], u[j + 4], 0x20), a[j + 4] = _mm256_permute2f128_ps(u[j], u[j + 4], 0x31);
}

/* power of the inverse transform of q x f, 8192 complex numbers each, for all 8192 places */
static void correlation(const float *q, const float *f, float *out)
{
    static __thread Z x[M], y[M];
    const V order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    for (int k = 0; k < M; k++) {
        Z a[2];
        const float *from[2] = {q + 16 * k, f + 16 * k};
        for (int j = 0; j < 2; j++) {
            F l = _mm256_loadu_ps(from[j]), h = _mm256_loadu_ps(from[j] + 8);
            a[j].r = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(l, h, 0x88), order), a[j].i = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(l, h, 0xdd), order);
        }
        x[k] = mul(a[0], a[1]);
    }
    rows(x, y);                                                                /* five passes: the result is in y */
    const F half = _mm256_set1_ps(0.70710678f);
    for (int s = 0; s < M; s += 8) {
        F r[8], i[8];
        Z a[8], e[4], o[4];
        for (int j = 0; j < 8; j++) { Z t = mul(y[s + j], join[s + j]); r[j] = t.r, i[j] = t.i; }
        transpose(r), transpose(i);
        for (int j = 0; j < 8; j++) a[j] = (Z){r[j], i[j]};
        for (int j = 0; j < 2; j++) {
            Z p = add(a[j], a[j + 4]), m = sub(a[j], a[j + 4]), g = add(a[j + 2], a[j + 6]), h = quarter(sub(a[j + 2], a[j + 6])), *b = j ? o : e;
            b[0] = add(p, g), b[1] = add(m, h), b[2] = sub(p, g), b[3] = sub(m, h);
        }
        o[1] = (Z){_mm256_mul_ps(half, _mm256_sub_ps(o[1].r, o[1].i)), _mm256_mul_ps(half, _mm256_add_ps(o[1].r, o[1].i))};
        o[2] = quarter(o[2]);
        o[3] = quarter((Z){_mm256_mul_ps(half, _mm256_sub_ps(o[3].r, o[3].i)), _mm256_mul_ps(half, _mm256_add_ps(o[3].r, o[3].i))});
        for (int j = 0; j < 4; j++) {
            Z p = add(e[j], o[j]), m = sub(e[j], o[j]);
            _mm256_storeu_ps(out + s + M * j, _mm256_fmadd_ps(p.r, p.r, _mm256_mul_ps(p.i, p.i)));
            _mm256_storeu_ps(out + s + M * (j + 4), _mm256_fmadd_ps(m.r, m.r, _mm256_mul_ps(m.i, m.i)));
        }
    }
}

/* q, f: transforms of the recording's phases (conjugate) and of the song, bands x 8192 complex. w: bands x starts, one over n times the song's energy under
   the recording. out, parts x starts: the evidence, summed over the bands of each part of the spectrum. A band that agrees with this song at many places (a
   long note, a loop) counts for less: v is its mean over all of them. starts is a multiple of 8, real of them are places in the song. */
void everywhere(const float *q, const float *f, const float *w, int64_t bands, int64_t starts, int64_t real, float n, float most, const int32_t *part, float *out)
{
    float r[ALL];
    const F scale = _mm256_set1_ps(1.0f / ALL / ALL), full = _mm256_set1_ps(most);
    for (int64_t b = 0; b < bands; b++) {
        const float *e = w + starts * b;
        float *o = out + starts * part[b], a[8], v = 0;
        F s = _mm256_setzero_ps();
        correlation(q + 2 * ALL * b, f + 2 * ALL * b, r);
        for (int64_t t = 0; t < starts; t += 8) {
            F p = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + t), scale), _mm256_loadu_ps(e + t));
            _mm256_storeu_ps(r + t, p);
            s = _mm256_add_ps(s, p);
        }
        _mm256_storeu_ps(a, s);
        for (int j = 0; j < 8; j++) v += a[j];
        v = v / real * n;
        if (v < 1.045f) v = 1.045f;
        if (n <= v) continue;
        F k = _mm256_set1_ps(n / v - 1);
        for (int64_t t = 0; t < starts; t += 8)
            _mm256_storeu_ps(o + t, _mm256_add_ps(_mm256_loadu_ps(o + t), _mm256_min_ps(_mm256_mul_ps(evidence(_mm256_loadu_ps(r + t)), k), full)));
    }
}
