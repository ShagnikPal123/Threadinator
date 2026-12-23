// Re-choose the codes inside llama.cpp's own IQ3_XXS / IQ2_XXS blocks so that the layer's OUTPUT error is smaller.
// The file format and size do not change: only which of the allowed codes, signs and scales are stored.
//   mode 0: error-feedback pass (GPTQ generalised to blocks of 8 weights that share a code), scales taken as given
//   mode 1: repeated clean-up sweeps on the exact error  trace((W-Q) H (W-Q)^T); every accepted change lowers it
// g++ -O3 -march=native -fopenmp -shared -fPIC refine.cpp -o librefine.so
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
typedef float f32;

struct Fmt { int half, ngrid; float ds; std::vector<f32> g, mono; int nm; };   // half: weights per grid index (4 or 8)
static Fmt fmt[2];                                                             // 0 = IQ3_XXS, 1 = IQ2_XXS

extern "C" void set_grid(int t, int half, int ngrid, float ds, const f32* grid) {
    Fmt& F = fmt[t]; F.half = half; F.ngrid = ngrid; F.ds = ds; F.g.assign(grid, grid + ngrid * half);
    F.nm = half * (half + 1) / 2; F.mono.assign((F.nm + half) * ngrid, 0);      // products g_i*g_j, one row each, then g_i
    for (int k = 0; k < ngrid; k++) { int c = 0;
        for (int i = 0; i < half; i++) for (int j = i; j < half; j++) F.mono[(c++) * ngrid + k] = grid[k*half+i] * grid[k*half+j] * (i == j ? 1 : 2);
        for (int i = 0; i < half; i++) F.mono[(c++) * ngrid + k] = grid[k*half+i]; }
}
static float h2f(uint16_t h) { return _cvtsh_ss(h); }
static uint16_t f2h(float f) { return _cvtss_sh(f, 0); }

struct Row {                                    // one row, unpacked
    int n; std::vector<f32> d; std::vector<int> l; std::vector<uint8_t> idx, sg; std::vector<f32> q;
};
static float step(const Fmt& F, const Row& r, int b32) { return r.d[b32 / 8] * (0.5f + r.l[b32]) * F.ds; }
static void unpack(int t, const uint8_t* p, Row& r) {
    const Fmt& F = fmt[t]; int nb = r.n / 256, ph = 8 / F.half; r.d.resize(nb); r.l.resize(nb*8); r.idx.resize(r.n / F.half); r.sg.resize(r.n / 8); r.q.resize(r.n);
    int bs = t == 0 ? 98 : 66;
    for (int i = 0; i < nb; i++) { const uint8_t* x = p + i * bs; uint16_t h; memcpy(&h, x, 2); r.d[i] = h2f(h); x += 2;
        for (int k = 0; k < 8; k++) { uint32_t a; const uint8_t* ix;
            if (t == 0) { ix = x + 8*k; memcpy(&a, x + 64 + 4*k, 4); } else { ix = x + 8*k; memcpy(&a, x + 8*k + 4, 4); }
            int b = i*8 + k; r.l[b] = a >> 28; memcpy(&r.idx[b*4*ph], ix, 4*ph);
            for (int g = 0; g < 4; g++) { uint8_t s = (a >> (7*g)) & 127; r.sg[b*4+g] = s | ((__builtin_popcount(s) & 1) << 7); } } }
}
static void pack(int t, uint8_t* p, const Row& r) {
    const Fmt& F = fmt[t]; int nb = r.n / 256, ph = 8 / F.half, bs = t == 0 ? 98 : 66;
    for (int i = 0; i < nb; i++) { uint8_t* x = p + i * bs; uint16_t h = f2h(r.d[i]); memcpy(x, &h, 2); x += 2;
        for (int k = 0; k < 8; k++) { int b = i*8 + k; uint32_t a = (uint32_t)r.l[b] << 28; for (int g = 0; g < 4; g++) a |= (uint32_t)(r.sg[b*4+g] & 127) << (7*g);
            memcpy(x + 8*k, &r.idx[b*4*ph], 4*ph); memcpy(t == 0 ? x + 64 + 4*k : x + 8*k + 4, &a, 4); } }
}
static void decode8(const Fmt& F, const Row& r, int g, f32* q) {
    f32 s = step(F, r, g / 4); int ph = 8 / F.half;
    for (int h = 0; h < ph; h++) for (int j = 0; j < F.half; j++) { int i = h*F.half + j; q[i] = s * F.g[r.idx[g*ph+h]*F.half + j] * ((r.sg[g] >> i) & 1 ? -1 : 1); }
}
// Lower q'Aq - 2b'q over the codes of one group of 8 (A 8x8). Starts from the stored state, never gets worse.
static void local(const Fmt& F, Row& r, int g, const f32* A, const f32* b, int iters) {
    int H = F.half, ph = 8 / H, K = F.ngrid; f32 s = step(F, r, g / 4), q[8]; if (s == 0) return; decode8(F, r, g, q);
    alignas(64) f32 cost[256];
    for (int it = 0; it < iters; it++) { bool ch = false;
        for (int h = 0; h < ph; h++) {
            f32 sg[8], bb[8]; int o = h * H;
            for (int i = 0; i < H; i++) { sg[i] = (r.sg[g] >> (o+i)) & 1 ? -1 : 1; f32 v = b[o+i]; for (int j = 0; j < 8; j++) if (j < o || j >= o+H) v -= A[(o+i)*8+j] * q[j]; bb[i] = v * sg[i]; }
            memset(cost, 0, sizeof cost); int c = 0;
            for (int i = 0; i < H; i++) for (int j = i; j < H; j++, c++) { f32 a = A[(o+i)*8+o+j] * sg[i] * sg[j] * s * s; const f32* m = &F.mono[c*K];
                #pragma omp simd
                for (int k = 0; k < K; k++) cost[k] += a * m[k]; }
            for (int i = 0; i < H; i++, c++) { f32 a = -2 * bb[i] * s; const f32* m = &F.mono[c*K];
                #pragma omp simd
                for (int k = 0; k < K; k++) cost[k] += a * m[k]; }
            int cur = r.idx[g*ph+h], best = cur; f32 bc = cost[cur] - 1e-6f * std::fabs(cost[cur]);
            for (int k = 0; k < K; k++) if (cost[k] < bc) { bc = cost[k]; best = k; }
            if (best != cur) { ch = true; r.idx[g*ph+h] = best; for (int i = 0; i < H; i++) q[o+i] = s * F.g[best*H+i] * sg[i]; } }
        f32 c1[8], Aq; for (int i = 0; i < 8; i++) { Aq = 0; for (int j = 0; j < 8; j++) Aq += A[i*8+j] * q[j]; c1[i] = 4*q[i]*q[i]*A[i*9] - 4*q[i]*(Aq - b[i]); }
        f32 bc = 0; int bi = -1, bj = -1;           // signs flip in pairs: the format allows only an even number of minus signs
        for (int i = 0; i < 8; i++) for (int j = i+1; j < 8; j++) { f32 v = c1[i] + c1[j] + 8*q[i]*q[j]*A[i*8+j]; if (v < bc - 1e-6f * std::fabs(c1[i])) { bc = v; bi = i; bj = j; } }
        if (bi >= 0) { ch = true; r.sg[g] ^= (1 << bi) | (1 << bj); }
        if (!ch) break; decode8(F, r, g, q); }
}
static double quad(const f32* e, const f32* H, int n) { double s = 0; for (int i = 0; i < n; i++) { f32 v = 0; const f32* h = H + (size_t)i*n;
    #pragma omp simd reduction(+:v)
    for (int j = 0; j < n; j++) v += h[j] * e[j]; s += (double)v * e[i]; } return s; }

// W: m x n targets (mode 0 overwrites a private copy). U: upper factor with inv(H) = U'U, only for mode 0.
extern "C" double refine(int t, int mode, int m, int n, const f32* W, const f32* H, const f32* U, uint8_t* blocks, int sweeps, int iters) {
    const Fmt& F = fmt[t]; size_t rb = (size_t)n / 256 * (t == 0 ? 98 : 66); int G = n / 8; double tot = 0;
    std::vector<f32> T(G * 64), A(G * 64);          // mode 0: local metric and feedback factor per group
    if (mode == 0) for (int g = 0; g < G; g++) {    // V = inv(U_gg) (upper), metric = V V'
        f32 V[64] = {0}; const auto u = [&](int i, int j) { return U[(size_t)(g*8+i)*n + g*8+j]; };
        for (int j = 7; j >= 0; j--) { V[j*9] = 1 / u(j, j); for (int i = j-1; i >= 0; i--) { double s = 0; for (int k = i+1; k <= j; k++) s += u(i, k) * V[k*8+j]; V[i*8+j] = -s / u(i, i); } }
        memcpy(&T[g*64], V, sizeof V); for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) { double s = 0; for (int k = 0; k < 8; k++) s += V[i*8+k] * V[j*8+k]; A[g*64+i*8+j] = s; } }
    #pragma omp parallel for schedule(dynamic, 8) reduction(+:tot)
    for (int i0 = 0; i0 < m; i0++) {
        Row r; r.n = n; unpack(t, blocks + i0 * rb, r); const f32* w0 = W + (size_t)i0 * n; std::vector<f32> w(w0, w0 + n), e(n), R(n);
        if (mode == 0) for (int g = 0; g < G; g++) {
            const f32* a = &A[g*64]; f32* x = &w[g*8]; f32 b[8], q[8]; int s = 0; for (int i = 0; i < 8; i++) if (x[i] < 0) s |= 1 << i;
            if (__builtin_popcount(s) & 1) { int j = 0; f32 mn = 1e30; for (int i = 0; i < 8; i++) { f32 v = x[i]*x[i]*a[i*9]; if (v < mn) mn = v, j = i; } s ^= 1 << j; }
            r.sg[g] = s; for (int i = 0; i < 8; i++) { b[i] = 0; for (int j = 0; j < 8; j++) b[i] += a[i*8+j] * x[j]; }
            local(F, r, g, a, b, 4); decode8(F, r, g, q); f32 z[8] = {0}; const f32* V = &T[g*64];
            for (int j = 0; j < 8; j++) for (int i = 0; i <= j; i++) z[j] += (x[i] - q[i]) * V[i*8+j];
            for (int k = 0; k < 8; k++) { const f32* u = U + (size_t)(g*8+k)*n; f32 zk = z[k];
                #pragma omp simd
                for (int j = g*8+8; j < n; j++) w[j] -= zk * u[j]; } }
        for (int g = 0; g < G; g++) decode8(F, r, g, &r.q[g*8]);
        for (int j = 0; j < n; j++) e[j] = w0[j] - r.q[j];
        auto residual = [&]() { std::fill(R.begin(), R.end(), 0.f); for (int j = 0; j < n; j++) if (f32 v = e[j]) { const f32* h = H + (size_t)j*n;
            #pragma omp simd
            for (int k = 0; k < n; k++) R[k] += v * h[k]; } };
        auto apply = [&](int o, int c, const f32* q) { for (int i = 0; i < c; i++) { f32 dl = q[i] - r.q[o+i]; if (dl == 0) continue; r.q[o+i] = q[i]; e[o+i] -= dl; const f32* h = H + (size_t)(o+i)*n;
            #pragma omp simd
            for (int k = 0; k < n; k++) R[k] -= dl * h[k]; } };
        if (mode == 1) { residual();
            for (int sw = 0; sw < sweeps; sw++) {
                for (int g = 0; g < G; g++) { f32 a[64], b[8], q[8]; for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) a[i*8+j] = H[(size_t)(g*8+i)*n + g*8+j];
                    for (int i = 0; i < 8; i++) { b[i] = R[g*8+i]; for (int j = 0; j < 8; j++) b[i] += a[i*8+j] * r.q[g*8+j]; }
                    local(F, r, g, a, b, iters); decode8(F, r, g, q); apply(g*8, 8, q);
                    if (g % 4 == 3) { int k = g / 4, o = k * 32; f32 L = 0.5f + r.l[k], u[32], nq[32]; double uu = 0, ur = 0;   // 4-bit scale of these 32
                        for (int i = 0; i < 32; i++) u[i] = r.q[o+i] / L;
                        for (int i = 0; i < 32; i++) { double v = 0; for (int j = 0; j < 32; j++) v += H[(size_t)(o+i)*n+o+j] * u[j]; uu += v * u[i]; ur += R[o+i] * u[i]; }
                        if (uu > 0) { int nl = std::clamp((int)std::lround(L + ur / uu - 0.5), 0, 15); if (nl != r.l[k]) { r.l[k] = nl; for (int i = 0; i < 32; i++) nq[i] = u[i] * (0.5f + nl); apply(o, 32, nq); } } }
                    if (g % 32 == 31) { int k = g / 32, o = k * 256; f32 d = r.d[k]; if (d == 0) continue; std::vector<f32> u(256), nq(256); double uu = 0, ur = 0;   // 16-bit scale of these 256
                        for (int i = 0; i < 256; i++) u[i] = r.q[o+i] / d;
                        for (int i = 0; i < 256; i++) { f32 v = 0; const f32* h = H + (size_t)(o+i)*n + o;
                            #pragma omp simd reduction(+:v)
                            for (int j = 0; j < 256; j++) v += h[j] * u[j]; uu += (double)v * u[i]; ur += (double)R[o+i] * u[i]; }
                        if (uu > 0) { f32 nd = h2f(f2h(d + ur / uu)); if (nd > 0 && nd != d) { r.d[k] = nd; for (int i = 0; i < 256; i++) nq[i] = u[i] * nd; apply(o, 256, nq.data()); } } } }
                residual(); } }
        pack(t, blocks + i0 * rb, r); tot += quad(e.data(), H, n);
    }
    return tot;
}
