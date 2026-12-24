/* Tonewitness inside a web page: v10's search at every place of every song and v9's judge, for sound at 16,384 Hz, so bins up to 7,900 Hz.
   Plain C with vectors of four, no library: the same file becomes WebAssembly for the page and a shared library for the test against v9.py (test_core.py).
   Left out: v9's third try, for a number that changes every quarter of a second (a phone that is carried about).

   clang --target=wasm32 -O3 -msimd128 -mbulk-memory -nostdlib -fvisibility=hidden -Wl,--no-entry,--allow-undefined,--export-dynamic,-z,stack-size=1048576 -o core.wasm core.c
   (not -ffast-math there: it changed the judge by up to 0.6 nats)
   gcc -O3 -ffast-math -march=native -shared -fPIC -o core.so core.c -lm */
#include <stdint.h>

double sin(double), cos(double), log(double), exp(double), sqrt(double), lgamma(double);
#define EXPORT __attribute__((visibility("default")))

enum { SR = 16384, N = 8192, SONG = 126 * SR, REC = 10 * SR + 512, FINE = 64, EVERY = 2, B = 6, DRIFTS = 31, SHARES = 9, QUARTERS = 41, CELLS = QUARTERS * 16 * 244 };          /* CELLS: frames x bins of ten seconds, the same for short and long frames */
typedef float V __attribute__((vector_size(16)));
typedef int32_t I __attribute__((vector_size(16)));
typedef struct { V r, i; } Z;
typedef struct { int w, lo, k, K, q, from[B + 1]; } Bins;                      /* samples of a frame, first bin, bins, the same filled up to fours, frames in a quarter second, bands */

static const double EDGE[B + 1] = {150, 300, 600, 1200, 2400, 4800, 7900}, SHARE[SHARES] = {0, .0005, .0015, .005, .015, .05, .15, .4, .8};
static const float MOST = 8;
static Bins bins[2];
static float turn[N][2];                                                       /* exp(-2 pi i k / N) */

EXPORT int16_t song[SONG];                                                     /* the piece that is looked at */
EXPORT float rec[REC];                                                         /* the recording, 16-bit size */
EXPORT double out[16];                                                         /* answers */
EXPORT float agree[244];                                                       /* for the page's picture: how much of each bin of the recording agrees with the title, 0 to 1 */
static int size;                                                               /* of the recording in samples */
static float u[2][CELLS * 2];                                      /* its phases, conjugate, in short and in long frames */
static int frames_of[2];
static Z Q[3][31][N];                                                          /* and their transforms for three clocks, every second bin, four side by side */
static int clocks;

static inline V all(float x) { return (V){x, x, x, x}; }
static inline V least(V a, V b) { I m = a < b; return (V)(((I)a & m) | ((I)b & ~m)); }
static inline V most(V a, V b) { I m = a > b; return (V)(((I)a & m) | ((I)b & ~m)); }
static inline Z add(Z a, Z b) { return (Z){a.r + b.r, a.i + b.i}; }
static inline Z sub(Z a, Z b) { return (Z){a.r - b.r, a.i - b.i}; }
static inline Z mul(Z a, V r, V i) { return (Z){a.r * r - a.i * i, a.r * i + a.i * r}; }

/* ln x for x > 0, right to 1e-5 */
static inline V ln(V x)
{
    I e = ((I)x >> 23) - 127;
    V m = (V)(((I)x & 0x7fffff) | 0x3f800000), z = (m - 1.41421356f) / (m + 1.41421356f), y = z * z;
    return __builtin_convertvector(e, V) * 0.69314718f + 0.34657359f + z * (2 + y * (0.66666667f + y * (0.4f + y * 0.285714f)));
}

/* four transforms of n numbers side by side (Stockham), from x over y; the result is where the function says */
static Z *fft(Z *x, Z *y, int n)
{
    int s = 1, step = N / n;
    if (__builtin_ctz(n) & 1) {
        for (int p = 0, h = n / 2; p < h; p++) {
            Z a = x[p], b = x[p + h];
            y[2 * p] = add(a, b), y[2 * p + 1] = mul(sub(a, b), all(turn[p * step][0]), all(turn[p * step][1]));
        }
        Z *z = x; x = y, y = z, n /= 2, s = 2, step *= 2;
    }
    for (; n > 1; n /= 4, s *= 4, step *= 4) {
        int q = n / 4;
        for (int p = 0; p < q; p++) {
            const float *a1 = turn[p * step], *a2 = turn[2 * p * step], *a3 = turn[3 * p * step];
            V r1 = all(a1[0]), i1 = all(a1[1]), r2 = all(a2[0]), i2 = all(a2[1]), r3 = all(a3[0]), i3 = all(a3[1]);
            for (int k = 0; k < s; k++) {
                Z a = x[k + s * p], b = x[k + s * (p + q)], c = x[k + s * (p + 2 * q)], d = x[k + s * (p + 3 * q)], e = add(a, c), f = sub(a, c), g = add(b, d), h = sub(b, d);
                h = (Z){h.i, -h.r};
                y[k + s * 4 * p] = add(e, g), y[k + s * (4 * p + 1)] = mul(add(f, h), r1, i1);
                y[k + s * (4 * p + 2)] = mul(sub(e, g), r2, i2), y[k + s * (4 * p + 3)] = mul(sub(f, h), r3, i3);
            }
        }
        Z *z = x; x = y, y = z;
    }
    return x;
}

EXPORT void start(void)
{
    for (int k = 0; k < N; k++) turn[k][0] = cos(6.283185307179586 * k / N), turn[k][1] = -sin(6.283185307179586 * k / N);
    for (int j = 0; j < 2; j++) {
        Bins *b = &bins[j];
        b->w = j ? 2048 : 512, b->lo = 160 * b->w / SR, b->q = SR / 2 / b->w;
        b->k = (7900 * b->w - 1) / SR + 1 - b->lo, b->K = (b->k + 3) & ~3;
        for (int e = 0, k = 0; e <= B; e++) { while (k < b->k && (double)(b->lo + k) * SR / b->w < EDGE[e]) k++; b->from[e] = k; }
    }
}

/* spectra of n frames, half overlapped, of the samples from `at` on (nothing outside len), every step-th bin: frames x bins (filled up to K) x 2 */
static void frames(const int16_t *x, const float *y, int len, int at, int j, int n, int step, int K, float *to)
{
    static Z a[2048], b[2048];
    static float win[2][2048];
    const Bins *s = &bins[j];
    int w = s->w, k = (s->k + step - 1) / step;
    if (win[j][1] == 0) for (int t = 0; t < w; t++) win[j][t] = 0.5 - 0.5 * cos(6.283185307179586 * t / w);
    for (int f = 0; f < n; f += 8) {
        for (int t = 0; t < w; t++) {
            float g = win[j][t];
            for (int l = 0; l < 4; l++) {
                int p = at + (f + l) * (w / 2) + t, q = p + 4 * (w / 2);
                a[t].r[l] = f + l < n && p >= 0 && p < len ? g * (x ? x[p] : y[p]) : 0;
                a[t].i[l] = f + l + 4 < n && q >= 0 && q < len ? g * (x ? x[q] : y[q]) : 0;
            }
        }
        Z *z = fft(a, b, w);
        for (int c = 0; c < K; c++) {
            int i = s->lo + c * step;
            Z p = z[i], m = z[w - i];
            for (int l = 0; l < 4; l++) {
                if (f + l < n) to[2 * ((f + l) * K + c)] = c < k ? 0.5f * (p.r[l] + m.r[l]) : 0, to[2 * ((f + l) * K + c) + 1] = c < k ? 0.5f * (p.i[l] - m.i[l]) : 0;
                if (f + l + 4 < n) to[2 * ((f + l + 4) * K + c)] = c < k ? 0.5f * (p.i[l] + m.i[l]) : 0, to[2 * ((f + l + 4) * K + c) + 1] = c < k ? 0.5f * (m.r[l] - p.r[l]) : 0;
            }
        }
    }
}

static float room[N * 124 * 2];                                                 /* a song's spectra */
static Z work[2][N];

/* takes n samples of rec */
EXPORT void hear(int n)
{
    size = n;
    for (int j = 0; j < 2; j++) {
        const Bins *b = &bins[j];
        int K = b->K, m = frames_of[j] = (n - b->w) / (b->w / 2) + 1;
        frames(0, rec, n, 0, j, m, 1, K, room);
        for (int t = 0; t < m; t++)
            for (int k = 0; k < K; k++) {
                float r = room[2 * (t * K + k)], i = room[2 * (t * K + k) + 1], a = 1 / (sqrt(r * r + i * i) + 1e-9);
                u[j][2 * (t * K + k)] = r * a, u[j][2 * (t * K + k) + 1] = -i * a;
            }
    }
    clocks = n > 2.5 * SR ? 3 : 1;
    for (int c = 0; c < clocks; c++)
        for (int g = 0; g < 31; g++) {
            Z *x = work[0];
            for (int t = 0; t < N; t++)
                for (int l = 0; l < 4; l++) {
                    int k = (4 * g + l) * EVERY;
                    if (t >= frames_of[0] || k >= bins[0].k) { x[t].r[l] = x[t].i[l] = 0; continue; }
                    double p = clocks > 1 ? 6.283185307179586 * (c - 1) * 3e-5 * (bins[0].lo + k) * 32 * t / 64 : 0;
                    float a = cos(p), b = sin(p), r = u[0][2 * (t * bins[0].K + k)], i = -u[0][2 * (t * bins[0].K + k) + 1];
                    x[t].r[l] = r * a - i * b, x[t].i[l] = r * b + i * a;
                }
            x = fft(x, work[1], N);
            for (int t = 0; t < N; t++) Q[c][g][t] = x[t];
        }
}

/* The evidence at every place of the piece, its first len samples; out: the three best, score and sample. */
EXPORT void search(int len)
{
    static Z F[N], S[N];
    static V e[N], w[N + 1], r[N];
    static float part[3][B][N], best[N];
    int frames_all = len / 256 - 1, n = frames_of[0], real = frames_all - n + 1, count[B] = {0};
    for (int j = 0; j < 6; j++) out[j] = -1;
    if (real < 1) return;
    frames(song, 0, len, 0, 0, frames_all, EVERY, 124, room);
    for (int c = 0; c < clocks; c++) for (int b = 0; b < B; b++) for (int s = 0; s < real; s++) part[c][b][s] = 0;
    for (int g = 0; g < 31; g++) {
        Z *x = work[0];
        V top = all(0), now = all(0);
        for (int t = 0; t < N; t++) {
            for (int l = 0; l < 4; l++) x[t].r[l] = t < frames_all ? room[2 * (t * 124 + 4 * g + l)] : 0, x[t].i[l] = t < frames_all ? room[2 * (t * 124 + 4 * g + l) + 1] : 0;
            w[t] = x[t].r * x[t].r + x[t].i * x[t].i;
        }
        for (int s = 0; s < real; s++) {                                       /* a running sum, begun again every 256 places so that nothing piles up */
            if (s % 256 == 0) { now = all(0); for (int t = s; t < s + n; t++) now += w[t]; }
            e[s] = most(now, all(0)), top = most(top, e[s]);
            now += w[s + n] - w[s];
        }
        for (int s = 0; s < real; s++) e[s] = 1 / ((float)n * (e[s] + 1e-3f * top + 1e-3f));
        x = fft(x, work[1], N);
        for (int t = 0; t < N; t++) S[t] = x[t];
        for (int c = 0; c < clocks; c++) {
            for (int t = 0; t < N; t++) {                                      /* conj(Q) S, with both parts changed over: the inverse by a forward transform */
                Z a = Q[c][g][t], b = S[t];
                F[t].i = a.r * b.r + a.i * b.i, F[t].r = a.r * b.i - a.i * b.r;
            }
            x = fft(F, work[1], N);
            V sum = all(0), scale = all(1.f / N / N);
            for (int s = 0; s < real; s++) r[s] = (x[s].r * x[s].r + x[s].i * x[s].i) * scale * e[s], sum += r[s];
            V v = most(sum / (float)real * (float)n, all(1.045f)), k = most((float)n / v - 1, all(0));
            for (int s = 0; s < real; s++) r[s] = least(-ln(1 - least(r[s], all(.9999999f))) * k, all(MOST));
            for (int l = 0; l < 4; l++) {
                int bin = (4 * g + l) * EVERY, b = 0;
                if (bin >= bins[0].k) continue;
                while (bin >= bins[0].from[b + 1]) b++;
                count[b] += c == 0;
                for (int s = 0; s < real; s++) part[c][b][s] += r[s][l];
            }
        }
    }
    for (int s = 0; s < real; s++) best[s] = 0;
    for (int c = 0; c < clocks; c++)
        for (int s = 0; s < real; s += 4) {
            V z = all(0);
            for (int b = 0; b < B; b++) {
                V p; for (int l = 0; l < 4; l++) p[l] = s + l < real ? part[c][b][s + l] : 0;
                p = most(p / (float)count[b], all(1)), z += (p - 1 - ln(p)) * (float)count[b];
            }
            for (int l = 0; l < 4; l++) if (s + l < real && z[l] > best[s + l]) best[s + l] = z[l];
        }
    for (int j = 0; j < 3; j++) {
        int m = 0;
        for (int s = 1; s < real; s++) if (best[s] > best[m]) m = s;
        if (best[m] < 0) break;
        out[2 * j] = best[m], out[2 * j + 1] = m * 256;
        for (int s = m > 2 ? m - 2 : 0; s < m + 3 && s < real; s++) best[s] = -1;
    }
}

/* v9.bound: Chernoff's bound for each band, then for the sum of the bands' exponents */
static double bound(const Bins *b, const float *g)
{
    double T = 0, s = 0;
    for (int j = 0; j < B; j++) {
        double r = 0, k = b->from[j + 1] - b->from[j];
        for (int i = b->from[j]; i < b->from[j + 1]; i++) r += g[i];
        r = r / k;
        if (r > 1) T += (r - 1 - log(r)) * k;
    }
    T /= 1.94;
    if (T < 1e-9) T = 1e-9;
    for (int j = 0; j < B; j++) s += exp(j * log(T) - lgamma(j + 1));
    return T - log(s);
}

/* v9.nats: the likelihood ratio, averaged over nine shares, each band with its own and all bands with one */
static double nats(const Bins *b, const float *g, const float *s, double part, const double *D)
{
    double one[SHARES] = {0}, own = 0, a = 0, top = -1e300;
    for (int j = 0; j < B; j++) {
        double L[SHARES], m = -1e300, x = 0;
        for (int h = 0; h < SHARES; h++) {
            double sum = 0, prod = 1, logs = 0;
            for (int i = b->from[j]; i < b->from[j + 1]; i++) {
                double p = SHARE[h] * s[i] * part;
                sum += (g[i] < MOST ? g[i] : MOST) * p / (1 + p), prod *= 1 + p;
                if (prod > 1e200) logs += log(prod), prod = 1;
            }
            L[h] = (sum - logs - log(prod)) / D[j], one[h] += L[h];
            if (L[h] > m) m = L[h];
        }
        for (int h = 0; h < SHARES; h++) x += exp(L[h] - m);
        own += m + log(x) - log(SHARES);
    }
    for (int h = 0; h < SHARES; h++) if (one[h] > top) top = one[h];
    for (int h = 0; h < SHARES; h++) a += exp(one[h] - top);
    a = top + log(a) - log(SHARES);
    top = a > own ? a : own;
    return top + log(exp(a - top) + exp(own - top)) - log(2);
}

static inline float one(float z, float e, float n, float v)
{
    float p = z / (n * e + 1e-3f), k = n / v - 1;
    if (p > .999999f) p = .999999f;
    return k > 0 ? -ln(all(1 - p))[0] * k : 0;
}

/* sums over t of x[t] conj(x[t + p]) for four bins at once, n numbers; the result is in x */
static Z *lags(Z *x, Z *y, int n, int m)
{
    for (int t = n; t < m; t++) x[t] = (Z){all(0), all(0)};
    Z *z = fft(x, y, m), *o = z == x ? y : x;
    for (int t = 0; t < m; t++) z[t] = (Z){(z[t].r * z[t].r + z[t].i * z[t].i) / (float)m, all(0)};
    return fft(z, o, m);                                                       /* of a real, forward: the conjugate of the inverse */
}

static float Y[CELLS * 2], uY[CELLS * 2];

/* v9.law for a try with one number: what comes back is counted once, in time and over the bins, and no quarter of a second may be needed */
static double law(int j, int at, double drift, const float *P)
{
    static float v[968], s[968], e[968], g[968], left[968], p[2 * QUARTERS + 2][968][2], E[2 * QUARTERS + 2][968], m2[968][2];
    const Bins *b = &bins[j];
    int n = frames_of[j], K = b->K, hop = b->w / 2, m = 1;
    while (m < 2 * n - 1) m *= 2;
    for (int k = 0; k < K; k++) e[k] = 0;
    for (int t = 0; t < n; t++)
        for (int k = 0; k < K; k++) {
            double f = -6.283185307179586 * (b->lo + k) * ((double)SR / b->w) * drift * t * hop / SR;
            float c = cos(f), d = sin(f), ur = u[j][2 * (t * K + k)], ui = u[j][2 * (t * K + k) + 1], r = ur * c - ui * d, i = ur * d + ui * c, x = Y[2 * (t * K + k)], y = Y[2 * (t * K + k) + 1];
            uY[2 * (t * K + k)] = r, uY[2 * (t * K + k) + 1] = i, e[k] += x * x + y * y;       /* here the recording's phases with the drift taken out */
        }
    static Z a1[2048], a2[2048], b1[2048], b2[2048], c1[2048], c2[2048], d1[2048], d2[2048];
    for (int k = 0; k < K; k += 4) {                                           /* v9.chance_one */
        V sr = all(0), si = all(0), sa = all(0), ee = all(0);
        for (int t = 0; t < n; t++) {
            V x, y, r, i;
            for (int l = 0; l < 4; l++) x[l] = Y[2 * (t * K + k + l)], y[l] = Y[2 * (t * K + k + l) + 1], r[l] = uY[2 * (t * K + k + l)], i[l] = uY[2 * (t * K + k + l) + 1];
            V q = x * x + y * y, a; for (int l = 0; l < 4; l++) a[l] = sqrt(q[l]);
            sr += r * x - i * y, si += r * y + i * x, sa += a, ee += q;
            a1[t] = (Z){a, all(0)}, b1[t] = (Z){a * r, a * i}, c1[t] = (Z){x, y}, d1[t] = (Z){q, all(0)};
        }
        Z *A = lags(a1, a2, n, m), *R = lags(b1, b2, n, m), *C = lags(c1, c2, n, m), *G = lags(d1, d2, n, m);
        V share = (sr * sr + si * si) / (sa * sa + 1e-3f), floor = 1e-6f * ee + 1e-9f, sum = all(0);
        for (int t = 1; t < n; t++) { V a = most(A[t].r, floor); sum += (R[t].r * C[t].r - R[t].i * C[t].i - share * G[t].r) / a; }
        sum = most(1 + 2 * sum / (ee + 1e-3f), all(.8f));
        for (int l = 0; l < 4; l++) v[k + l] = sum[l];
    }
    int half = (400 * b->w / SR | 1) / 2;
    for (int k = 0; k < b->k; k++) {                                           /* v9.weight */
        double sum = 0, looks = n / v[k] - 1;
        for (int i = k - half; i <= k + half; i++) sum += e[i < 0 ? 0 : i >= b->k ? b->k - 1 : i];
        s[k] = looks > 0 ? looks * sqrt(e[k] / (sum / (2 * half + 1) + 1e-9)) : 0;
    }
    int from = SR / b->w < n / 4 ? SR / b->w : n / 4, count = n / 2 + 1 - from; /* v9.alike, the recording moved against the song */
    double D[B], x1[B] = {0}, x2[B] = {0};
    for (int o = from; o <= n / 2; o++) {
        static V mr[242], mi[242];
        for (int k = 0; k < K / 4; k++) mr[k] = mi[k] = all(0);
        for (int t = 0; t < n; t++) {
            const float *x = uY + 2 * t * K, *y = Y + 2 * ((t + o) % n) * K;
            for (int k = 0; k < K / 4; k++) {
                const V *p1 = (const V *)(x + 8 * k), *q1 = (const V *)(y + 8 * k);
                V xr = __builtin_shufflevector(p1[0], p1[1], 0, 2, 4, 6), xi = __builtin_shufflevector(p1[0], p1[1], 1, 3, 5, 7), yr = __builtin_shufflevector(q1[0], q1[1], 0, 2, 4, 6), yi = __builtin_shufflevector(q1[0], q1[1], 1, 3, 5, 7);
                mr[k] += xr * yr - xi * yi, mi[k] += xr * yi + xi * yr;
            }
        }
        for (int d = 0; d < B; d++) {
            double x = 0;
            for (int k = b->from[d]; k < b->from[d + 1]; k++) { float r = mr[k / 4][k % 4], i = mi[k / 4][k % 4], z = one(r * r + i * i, e[k], n, v[k]); x += ((z < MOST ? z : MOST) - 1) * s[k]; }
            x1[d] += x, x2[d] += x * x;
        }
    }
    for (int d = 0; d < B; d++) {
        double mean = x1[d] / count, var = x2[d] / count - mean * mean, q = 1e-9;
        for (int k = b->from[d]; k < b->from[d + 1]; k++) q += (double)s[k] * s[k];
        D[d] = (var + (mean > 0 ? mean * mean : 0)) / q;
        if (!(D[d] > 1.94)) D[d] = 1.94;
    }
    for (int k = 0; k < b->k; k++) g[k] = one(P[k], e[k], n, v[k]);
    double full = nats(b, g, s, 1, D);
    int eighth = b->q / 2, blocks = (n + eighth - 1) / eighth;
    if (blocks < 6) return full;
    double part = 1 - (double)b->q / n;
    for (int i = 0; i < blocks; i++) for (int k = 0; k < K; k++) p[i][k][0] = p[i][k][1] = E[i][k] = 0;
    for (int k = 0; k < K; k++) m2[k][0] = m2[k][1] = 0;
    for (int t = 0; t < n; t++)
        for (int k = 0; k < K; k++) {
            float r = uY[2 * (t * K + k)], i = uY[2 * (t * K + k) + 1], x = Y[2 * (t * K + k)], y = Y[2 * (t * K + k) + 1], zr = r * x - i * y, zi = r * y + i * x;
            p[t / eighth][k][0] += zr, p[t / eighth][k][1] += zi, E[t / eighth][k] += x * x + y * y, m2[k][0] += zr, m2[k][1] += zi;
        }
    for (int i = 0; i + 1 < blocks; i++) {
        for (int k = 0; k < b->k; k++) {
            float r = m2[k][0] - p[i][k][0] - p[i + 1][k][0], y = m2[k][1] - p[i][k][1] - p[i + 1][k][1], l = e[k] - E[i][k] - E[i + 1][k];
            left[k] = l > 1e-3f * e[k] ? l : 1e-3f * e[k], g[k] = one(r * r + y * y, left[k], n * part, v[k]);
        }
        double z = nats(b, g, s, part, D);
        if (z < full) full = z;
    }
    return full;
}

/* The recording against the song in `song` (len samples) if it begins at sample `at`, give or take 1/64 s. laws 0: the first look only; 1: v9's law too.
   out: nats, sample, drift. */
EXPORT double judge(int len, int at, int laws)
{
    static float p[QUARTERS][968][2], e[968], P[968], best[968], g[968], keep[CELLS * 2];
    out[0] = -1e9;
    for (int j = 0; j < 2; j++) {
        const Bins *b = &bins[j];
        int n = frames_of[j], K = b->K, step = j ? 3 * FINE : FINE, wide = 4 * FINE / step * step, blocks = (n + b->q - 1) / b->q, where = 0, d0 = 0;
        double top = -1e9;
        for (int s = at - wide; s <= at + wide; s += step) {
            frames(song, 0, len, s, j, n, 1, K, Y);
            for (int i = 0; i < blocks; i++) for (int k = 0; k < K; k++) p[i][k][0] = p[i][k][1] = 0;
            for (int k = 0; k < K; k++) e[k] = 0;
            for (int t = 0; t < n; t++) {
                float *q = p[t / b->q][0]; const float *y = Y + 2 * t * K, *x = u[j] + 2 * t * K;
                for (int k = 0; k < K; k++) q[2 * k] += x[2 * k] * y[2 * k] - x[2 * k + 1] * y[2 * k + 1], q[2 * k + 1] += x[2 * k] * y[2 * k + 1] + x[2 * k + 1] * y[2 * k], e[k] += y[2 * k] * y[2 * k] + y[2 * k + 1] * y[2 * k + 1];
            }
            int better = 0;
            for (int d = 0; d < DRIFTS; d++) {
                for (int k = 0; k < b->k; k++) {
                    double f = -6.283185307179586 * (b->lo + k) * ((double)SR / b->w) * (d - 15) * 4e-6 / 4;
                    float c = cos(f), i = sin(f), r1 = 1, i1 = 0, r = 0, m = 0;
                    for (int q = 0; q < blocks; q++) { r += r1 * p[q][k][0] - i1 * p[q][k][1], m += r1 * p[q][k][1] + i1 * p[q][k][0]; float x = r1 * c - i1 * i; i1 = r1 * i + i1 * c, r1 = x; }
                    P[k] = r * r + m * m, g[k] = one(P[k], e[k], n, 1.045f);
                    if (g[k] > MOST) g[k] = MOST;
                }
                double z = bound(b, g);
                if (z > top) { top = z, where = s, d0 = d, better = 1; for (int k = 0; k < b->k; k++) best[k] = P[k]; }
            }
            if (better && laws) __builtin_memcpy(keep, Y, sizeof(float) * 2 * n * K);
        }
        if (laws) { __builtin_memcpy(Y, keep, sizeof(float) * 2 * n * K); top = law(j, where, (d0 - 15) * 4e-6, best); }
        if (laws && !j) for (int k = 0; k < 244; k++) {
            float all_of_it = 1e-3;
            if (k < b->k) for (int t = 0; t < n; t++) all_of_it += Y[2 * (t * K + k)] * Y[2 * (t * K + k)] + Y[2 * (t * K + k) + 1] * Y[2 * (t * K + k) + 1];
            agree[k] = k < b->k ? sqrt(best[k] / (n * all_of_it)) : 0;
        }
        if (top > out[0]) out[0] = top, out[1] = where, out[2] = (d0 - 15) * 4e-6;
    }
    return out[0];
}
