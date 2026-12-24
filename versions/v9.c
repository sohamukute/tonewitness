/* v9.py's scan by phase. Spectra come in blocks of 8 bins of 16-bit pairs (real, imaginary), frame after frame.
   For every start of the song and every bin, how well do song and recording keep one common phase step over all frames of the recording?
   The step itself is free in each bin: that is the unknown room, loudspeaker and microphone.

   gcc -O3 -march=native -shared -fPIC -o v9.so v9.c -lm */
#include <immintrin.h>
#include <stdint.h>

typedef __m256 F;
typedef __m256i V;

/* -ln(1 - c) for 0 <= c < 1 */
static inline F evidence(F c)
{
    F x = _mm256_sub_ps(_mm256_set1_ps(1), _mm256_min_ps(c, _mm256_set1_ps(0.9999999f)));
    V i = _mm256_castps_si256(x), e = _mm256_srli_epi32(_mm256_sub_epi32(i, _mm256_set1_epi32(0x3f3504f3)), 23);
    e = _mm256_srai_epi32(_mm256_slli_epi32(e, 24), 24);
    F m = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_sub_epi32(i, _mm256_slli_epi32(e, 23))), _mm256_set1_ps(1)), p = _mm256_set1_ps(7.0376836292e-2f);
    const float q[] = {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f};
    for (int j = 0; j < 8; j++) p = _mm256_fmadd_ps(p, m, _mm256_set1_ps(q[j]));
    F z = _mm256_mul_ps(m, m), y = _mm256_add_ps(_mm256_fmadd_ps(_mm256_mul_ps(z, m), p, _mm256_mul_ps(z, _mm256_set1_ps(-0.5f))), m);
    return _mm256_fnmsub_ps(_mm256_cvtepi32_ps(e), _mm256_set1_ps(0.69314718f), y);
}

/* Energy of 8 bins from frame a to frame z of a running sum. In 64 bits it is exact: in 32 bits a quiet end after a loud part drowned in rounding, and every song matched it. */
static inline F window(const double *z, const double *a)
{
    __m256d l = _mm256_loadu_pd(z), h = _mm256_loadu_pd(z + 4);
    if (a) l = _mm256_sub_pd(l, _mm256_loadu_pd(a)), h = _mm256_sub_pd(h, _mm256_loadu_pd(a + 4));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(l)), _mm256_cvtpd_ps(h), 1);
}

/* song: blocks x frames x 8 x 2. run: blocks x frames x 8, for every bin the energy of this frame and of every STEPth one before it.
   u: blocks x n x 8 x 2, the recording, and v the same turned by a quarter. least: energy that is as good as none.
   A start uses song frames start + step t, t < n. band: which of the bands a block belongs to.
   out: starts x bands x 2, sums over bins: as they are, and with every bin cut at most (a steady tone that both hold by chance must not decide). */
void scan(const int16_t *song, const double *run, int64_t blocks, int64_t frames, const int16_t *u, const int16_t *v, int64_t n, int64_t step,
          float scale, float most, const int32_t *band, int64_t bands, int64_t starts, float *out)
{
    for (int64_t b = 0; b < blocks; b++) {
        const int16_t *y = song + b * frames * 16;
        const double *e = run + b * frames * 8;
        const V *p = (const V *)(u + b * n * 16), *q = (const V *)(v + b * n * 16);
        for (int64_t s = 0; s < starts; s += 2) {
            V r0 = _mm256_setzero_si256(), i0 = r0, r1 = r0, i1 = r0;
            int two = s + 1 < starts;
            for (int64_t t = 0; t < n; t++) {
                const V *a = (const V *)(y + (s + t * step) * 16);
                V P = _mm256_load_si256(p + t), Q = _mm256_load_si256(q + t), x0 = _mm256_load_si256(a), x1 = _mm256_load_si256(a + two);
                r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(x0, P)); i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(x0, Q));
                r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(x1, P)); i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(x1, Q));
            }
            for (int k = 0; k <= two; k++) {
                F r = _mm256_cvtepi32_ps(k ? r1 : r0), i = _mm256_cvtepi32_ps(k ? i1 : i0);
                F w = window(e + (s + k + (n - 1) * step) * 8, s + k >= step ? e + (s + k - step) * 8 : 0);
                F c = _mm256_div_ps(_mm256_mul_ps(_mm256_fmadd_ps(r, r, _mm256_mul_ps(i, i)), _mm256_set1_ps(scale)), _mm256_add_ps(w, _mm256_set1_ps(1)));
                F z = evidence(c);
                float *o = out + ((s + k) * bands + band[b]) * 2;
                F h = _mm256_hadd_ps(z, _mm256_min_ps(z, _mm256_set1_ps(most)));
                __m128 g = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
                g = _mm_hadd_ps(g, g);
                o[0] += _mm_cvtss_f32(g); o[1] += _mm_cvtss_f32(_mm_shuffle_ps(g, g, 1));
            }
        }
    }
}

/* For v9.py's chance_many. Blocks of q of the n frames; Y: song, r: how alike the recording is to itself p frames later (both n x K x 2), m: what the match itself puts there,
   noise: of |r|^2, e: energy of the song (n x K). own: blocks x K, sums over the pairs of frames in one block; others: K, squared sums for pairs of blocks, less their noise. */
void pairs(int64_t n, int64_t K, int64_t q, const float *restrict Y, const float *restrict r, const float *restrict m, const float *restrict noise,
           const float *restrict e, float *restrict sum, double *restrict own, double *restrict others)
{
    float *restrict a = sum, *restrict b = sum + K, *restrict c = sum + 2 * K;
    for (int64_t i = 0; i < n; i += q)
        for (int64_t j = i; j < n; j += q) {
            for (int64_t k = 0; k < 3 * K; k++) sum[k] = 0;
            for (int64_t t = i; t < i + q && t < n; t++)
                for (int64_t s = j > t ? j : t + 1; s < j + q && s < n; s++) {
                    const float *x = Y + t * K * 2, *y = Y + s * K * 2, *R = r + (s - t) * K * 2, *M = m + (s - t) * K, *N = noise + (s - t) * K, *f = e + t * K, *g = e + s * K;
                    for (int64_t k = 0; k < K; k++) {
                        float u = x[2 * k] * y[2 * k] + x[2 * k + 1] * y[2 * k + 1], v = x[2 * k + 1] * y[2 * k] - x[2 * k] * y[2 * k + 1], E = f[k] * g[k];
                        a[k] += R[2 * k] * u - R[2 * k + 1] * v - M[k] * E;
                        b[k] += R[2 * k] * v + R[2 * k + 1] * u;
                        c[k] += E * N[k];
                    }
                }
            for (int64_t k = 0; k < K; k++)
                if (i == j) own[i / q * K + k] = a[k];
                else others[k] += (double)a[k] * a[k] + (double)b[k] * b[k] - c[k];
        }
}
