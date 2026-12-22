// Final transform-domain refinement of an accepted inter prediction.
#include "pframe_trellis.h"

#include "dev_common.cuh"
#include "dev_tx.cuh"
#include "rc_inv.cuh"
#include "inter_tables.h"
#include "gpu_coeff_payload.cuh"
#include "pframe_tile.cuh"

GP_DEFINE_TABLE_UPLOAD(gp_upload_tables_trellis)

namespace pf {
namespace {

// Each warp owns its scratch, with a smaller footprint on 8/16 blocks.
// The 64-point transform keeps just the first 32 coefficients per axis.
struct Workspace {
    float *tmp;
    int16_t *res, *q, *cand, *order;

    __host__ __device__ static int words(int side) {
        const int n = side > 32 ? 32 : side;
        return (side + 1) * n + (side * side + 3 * n * n) / 2;
    }
    __device__ Workspace(float *pool, int side) {
        const int n = side > 32 ? 32 : side;
        tmp = pool + (threadIdx.x >> 5) * words(side);
        res = reinterpret_cast<int16_t *>(tmp + (side + 1) * n);
        q = res + side * side;
        cand = q + n * n;
        order = cand + n * n;
    }
};

constexpr unsigned kAll = 0xffffffffu;
__device__ __forceinline__ int laneId() { return int(threadIdx.x) & 31; }

__device__ int transformSize(int lw, int lh) {
    for (int i = 0; i < 19; ++i)
        if (AV1G_T(Tx_Width_Log2)[i] == lw && AV1G_T(Tx_Height_Log2)[i] == lh) return i;
    return AV1G_TX_4X4;
}

// inter_tx_type default CDFs (spec Default_Inter_Tx_Type_Set1/2/3_Cdf) for the type bits of the search
__constant__ uint16_t kTxSet1Cdf[2][16] = {
    {4458, 5560, 7695, 9709, 13330, 14789, 17537, 20266, 21504, 22848, 23934, 25474, 27727, 28915, 30631, 32768},
    {1645, 2573, 4778, 5711, 7807, 8622, 10522, 15357, 17674, 20408, 22517, 25010, 27116, 28856, 30749, 32768}};
__constant__ uint16_t kTxSet2Cdf[12] = {770, 2421, 5225, 12907, 15819, 18927, 21561, 24089, 26595, 28526, 30529, 32768};
__constant__ uint16_t kTxSet3Cdf[4][2] = {{16384, 32768}, {4167, 32768}, {1998, 32768}, {748, 32768}};
__device__ float interTypeBits(int set, int sq, int idx) {
    const uint16_t *c = set == AV1G_TX_SET_INTER_1 ? kTxSet1Cdf[sq] : set == AV1G_TX_SET_INTER_2 ? kTxSet2Cdf : kTxSet3Cdf[sq];
    const int p = c[idx] - (idx ? c[idx - 1] : 0);
    return -log2f((float)max(p, 1) * (1.f / 32768.f));
}


// Estimate coding decisions against the same coefficient syntax as the
// initial transform pass. All costs here are relative to an empty residual.
struct Tx {
    EvalIn e;
    const uint16_t *scan;
    int w, h, tw, th, lw, lh, n, den, cls;
    float gain, typeBits, lambda, boost;

    __device__ float difference(int pos, int level, const float *tmp) const {
        if (!level) return 0;
        const int step = pos ? e.acQ : e.dcQ;
        const float dq = float(av1g_dequant_coef<8>(level, step, den));
        const int col = pos & (tw - 1), row = pos >> min(5, lw);
        const float v = tmp[row * (w + 1) + col];
        const float x = float(col << (6 - lw)) * (1.f / 64.f);
        const float y = float(row << (6 - lh)) * (1.f / 64.f);
        const float weight = 1.f + boost / (1.f + 64.f * (x * x + y * y));
        return gain * weight * (dq * (dq - 2.f * v));
    }

    __device__ float fixed(int eob) const {
        return base_bits(e, eob) + (eob ? typeBits : 0.f);
    }

    __device__ float rate(int c, int eob, const int16_t *q) const {
        return coeff_bits(c, eob, q, scan, e.txSz, cls, e.plane > 0, e.dcCtx, e.C);
    }

    __device__ int last(const int16_t *q) const {
        int maxC = 0;
        for (int c = laneId(); c < n; c += 32)
            if (q[scan[c]]) maxC = c + 1;
        return warp_max(maxC);
    }

    __device__ __noinline__ float cost(const int16_t *q, int eob, const float *tmp) const {
        float dist = 0;
        float sum = 0;
        for (int c = laneId(); c < eob; c += 32) {
            const int pos = scan[c];
            dist += difference(pos, q[pos], tmp);
            sum += rate(c, eob, q);
        }
        const float bits = fixed(eob) + warp_sum(sum);
        // A following candidate may overwrite coefficients in another lane's scan.
        __syncwarp();
        return warp_sum(dist) + lambda * bits;
    }

    __device__ __noinline__ void inverse(int16_t *q, int16_t *res) const {
        const int rk = av1g_row_kind(e.txType), ck = av1g_col_kind(e.txType);
        const bool rect = abs(lw - lh) == 1;
        const int rs = AV1G_T(Transform_Row_Shift)[e.txSz];
        for (;;) {
            uint32_t bad = 0;
            for (int i = laneId(); i < h; i += 32) {
#define ROW(L) case L: bad |= rci::row<L, 8>(i, th, tw, q, e.dcQ, e.acQ, nullptr, den, rect, rk, rs, res); break;
                switch (lw) { ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) }
#undef ROW
            }
            __syncwarp();
            for (int i = laneId(); i < w; i += 32) {
#define COL(L) case L: bad |= rci::col<L>(i, w, ck, res); break;
                switch (lh) { COL(2) COL(3) COL(4) COL(5) COL(6) }
#undef COL
            }
            __syncwarp();
            if (!__any_sync(kAll, bad != 0)) return;
            for (int i = laneId(); i < n; i += 32) q[i] = int16_t(q[i] / 2);
            __syncwarp();
        }
    }

    // Search every possible end of block in a single warp pass. Price
    // each prefix's final symbol as coeff_base_eob, plus its own EOB
    // class, extra bit, low bits, and possible transform-type signal.
    // For efficiency, interior symbols use the current contexts. The
    // exact contexts of the chosen prefix are re-evaluated afterwards.
    __device__ __noinline__ int shorten(Workspace &s, int eob) const {
        const int lane = laneId();
        int16_t *q = s.q;
        float best = lambda * fixed(0), prefix = 0;
        int cut = 0;
        for (int base = 0; base < eob; base += 32) {
            const int c = base + lane;
            const int pos = c < eob ? scan[c] : 0;
            const int v = c < eob ? int(q[pos]) : 0;
            const float normal = c < eob ? rate(c, n + 1, q) : 0.f;
            float sum = difference(pos, v, s.tmp) + lambda * normal;
#pragma unroll
            for (int step = 1; step < 32; step <<= 1) {
                const float left = __shfl_up_sync(kAll, sum, step);
                if (lane >= step) sum += left;
            }
            if (v) {
                const float j = prefix + sum + lambda * (fixed(c + 1) + rate(c, c + 1, q) - normal);
                if (j < best) {
                    best = j;
                    cut = c + 1;
                }
            }
            prefix += __shfl_sync(kAll, sum, 31);
        }
#pragma unroll
        for (int step = 16; step; step >>= 1) {
            const float other = __shfl_xor_sync(kAll, best, step);
            const int at = __shfl_xor_sync(kAll, cut, step);
            if (other < best || (other == best && at < cut)) {
                best = other;
                cut = at;
            }
        }
        __syncwarp();
        for (int c = cut + lane; c < eob; c += 32) q[scan[c]] = 0;
        __syncwarp();
        return cut;
    }

    // The five reference offsets plus the symbol itself have distinct
    // residues under each of these linear maps. Thus two simultaneous
    // level trials never share a symbol or a context dependency.
    __device__ __forceinline__ int colour(int y, int x) const {
        if (cls == AV1G_TX_CLASS_2D) return (3 * y + x) % 7;
        return (cls == AV1G_TX_CLASS_HORIZ ? 5 * y + x : y + 5 * x) % 6;
    }

    // Eight lanes work on one trial. The symbol and the five possible
    // dependent contexts are priced concurrently, then accumulated in
    // their original order. Different trials in a group are independent.
    __device__ __noinline__ float local(int c, int eob, const Workspace &s) const {
        const int k = laneId() & 7;
        const int pos = c < eob ? scan[c] : 0;
        int other = k ? eob : c;
        if (k >= 1 && k <= 5 && c < eob) {
            const int row = (pos >> min(5, lw)) - AV1G_T(Sig_Ref_Diff_Offset)[cls][k - 1][0];
            const int col = (pos & (tw - 1)) - AV1G_T(Sig_Ref_Diff_Offset)[cls][k - 1][1];
            if (row >= 0 && col >= 0) other = s.order[row * tw + col];
        }
        const float value = other < eob ? rate(other, eob, s.q) : 0.f;
        float bits = value;
#pragma unroll
        for (int j = 1; j <= 5; ++j) bits += __shfl_down_sync(kAll, value, j, 8);
        return difference(pos, s.q[pos], s.tmp) + lambda * bits;
    }

    __device__ __noinline__ void polish(Workspace &s, int eob) const {
        const int lane = laneId();
        // Build a compact work list per independent set. Update the end
        // symbol only if it stays nonzero, leaving cuts to shorten().
        const int colours = cls == AV1G_TX_CLASS_2D ? 7 : 6;
        for (int group = 0; group < colours; ++group) {
            int count = 0;
            for (int base = 0; base < eob; base += 32) {
                const int c = base + lane;
                const int pos = c < eob ? scan[c] : 0;
                const int v = s.q[pos];
                const bool use = c < eob && v && (c + 1 != eob || abs(v) > 1) &&
                                 colour(pos >> min(5, lw), pos & (tw - 1)) == group;
                const unsigned mask = __ballot_sync(kAll, use);
                if (use) s.cand[count + __popc(mask & ((1u << lane) - 1))] = int16_t(c);
                count += __popc(mask);
            }
            __syncwarp();
            for (int base = 0; base < count; base += 4) {
                const int id = base + (lane >> 3);
                const bool active = !(lane & 7) && id < count;
                const int c = id < count ? s.cand[id] : eob;
                const int pos = active ? scan[c] : 0;
                const int start = active ? s.q[pos] : 0;
                const float old = local(c, eob, s);
                const int test = start + (start < 0 ? 1 : -1);
                __syncwarp();
                if (active) s.q[pos] = int16_t(test);
                __syncwarp();
                const float next = local(c, eob, s);
                __syncwarp();
                if (active && !(next < old)) s.q[pos] = int16_t(start);
                __syncwarp();
            }
        }
    }
};


__device__ __noinline__ int refineTransform(Workspace &s, const ResidualPass &p,
                                             int plane, int x0, int y0, int lw, int lh, int type,
                                             bool split, bool skipped, bool &coded) {
    const Frame &f = p.f;
    const int lane = laneId(), sub = int(plane > 0);
    const int pw = f.w >> sub, ph = f.h >> sub, stride = f.aw >> sub;
    const size_t planeAt = plane ? size_t(f.w) * f.h + size_t(plane - 1) * pw * ph : 0;
    const size_t coeffAt = plane ? size_t(f.aw) * f.ah + size_t(plane - 1) * stride * (f.ah / 2) : 0;
    int16_t *dst = p.levels + coeffAt + size_t(y0) * stride + x0;
    Tx t{};
    t.lw = lw; t.lh = lh;
    t.w = 1 << lw; t.h = 1 << lh;
    t.tw = min(t.w, 32); t.th = min(t.h, 32);
    t.n = t.tw * t.th;
    EvalIn &e = t.e;
    e.txSz = transformSize(lw, lh);
    e.txType = type;
    e.dcQ = av1g_dc_q(p.qindex);
    e.acQ = av1g_ac_q(min(255, max(0, p.qindex + (plane ? p.uvAcDelta : 0))));
    e.C = g_cost[p.qctx];
    e.skipCtx = plane ? 7 : split ? 2 : 0;
    e.intraDir = -1;
    e.plane = plane;
    t.lambda = p.lambda * p.scale;
    t.gain = g_txg[e.txSz][type];
    t.scan = av1g_get_scan(e.txSz, type);
    t.cls = av1g_tx_class(type);
    t.den = av1g_dq_denom(e.txSz);
    // Reopening a skip also requires signalling the residual.
    t.typeBits = skipped ? 3.f : 0.f;
    if (!plane) {
        const int set = pft2::interTxSet(e.txSz, p.reduced);
        const int sqr = AV1G_T(Tx_Size_Sqr)[e.txSz];
        if (set != AV1G_TX_SET_DCTONLY) {
            const int index = pft2::interTxIndex(set, type);
            t.typeBits += interTypeBits(set, sqr, index);
        }
    }
    // A committed skip has no levels. Read in scan order so the original
    // EOB is obtained without a second traversal of shared memory.
    int last = 0;
    if (!skipped) {
        for (int c = lane; c < t.n; c += 32) {
            const int i = t.scan[c];
            const int level = dst[(i >> min(5, lw)) * stride + (i & (t.tw - 1))];
            s.q[i] = int16_t(level);
            if (level) last = c + 1;
        }
        __syncwarp();
    }
    const int old = warp_max(last);
    const int area = t.w * t.h;
    const uint8_t *src = f.src[plane];
    const int pitch = f.pitch[plane];
    int sum = 0, square = 0, samples = 0;
    for (int i = lane; i < area; i += 32) {
        const int x = x0 + (i & (t.w - 1)), y = y0 + (i >> lw);
        int d = 0;
        if (x < pw && y < ph) {
            const int v = src[y * pitch + x];
            d = v - p.pred[planeAt + size_t(y) * pw + x];
            sum += v;
            square += v*v;
            samples++;
        }
        s.res[i] = int16_t(d);
    }
    __syncwarp();
    const float scale = 1.f / float(max(1, warp_sumi(samples)));
    const float mean = float(warp_sumi(sum)) * scale;
    const float var = fmaxf(0.f, float(warp_sumi(square)) * scale - mean * mean);
    // Put additional weight on low spatial frequencies. The response
    // rolls off with distance from DC. Smooth patches receive the largest
    // correction, reducing visible steps across otherwise flat surfaces.
    const float flat = 225.f / (var + 225.f);
    t.boost = plane ? 0.f : 2.f + 3.f * flat;
    warp_fwd_rt(s.res, s.tmp, t.w, t.h, e.txSz, type);
    // When the derived chroma transform changes the old coefficients
    // cannot be reused, even if they cost fewer bits.
    const float initial = plane ? 1.e36f : (old ? t.cost(s.q, old, s.tmp) : t.lambda * t.fixed(0));
    {
        // Include new nonzero candidates near the dead-zone threshold.
        for (int i = lane; i < t.n; i += 32) {
            const float v = s.tmp[(i >> min(5, lw)) * (t.w + 1) + (i & (t.tw - 1))];
            const int step = i ? e.acQ : e.dcQ;
            const int mag = min(16383, int(fabsf(v) * float(t.den) / float(step) + 0.5f));
            s.q[i] = int16_t(v < 0 ? -mag : mag);
        }
        __syncwarp();
    }
    int eob = t.last(s.q);
    if (eob) eob = t.shorten(s, eob);
    if (eob > 1 || (eob && abs(s.q[0]) > 1)) {
        for (int i = lane; i < t.n; i += 32) s.order[t.scan[i]] = int16_t(i);
        __syncwarp();
        t.polish(s, eob);
        eob = t.shorten(s, eob);
    }
    if (!old && !eob) {
        coded = false;
        return AV1G_DCT_DCT;
    }
    const float best = t.cost(s.q, eob, s.tmp);
    if (best >= initial) {
        coded = old != 0;
        return type;
    }
    if (eob) {
        t.inverse(s.q, s.res);
        eob = t.last(s.q);
    }
    const int ud = av1g_flip_ud(type), lr = av1g_flip_lr(type);
    auto pixel = [&](int i, int offset) {
        const int row = i >> lw, col = i & (t.w - 1);
        const int j = (ud ? t.h - 1 - row : row) * t.w + (lr ? t.w - 1 - col : col);
        const int r = eob ? s.res[j] : 0;
        return min(255, max(0, int(p.pred[planeAt + offset]) + r));
    };
    for (int i = lane; i < t.n; i += 32) dst[(i >> min(5, lw)) * stride + (i & (t.tw - 1))] = s.q[i];
    for (int i = lane; i < area; i += 32) {
        const int x = x0 + (i & (t.w - 1)), y = y0 + (i >> lw);
        if (x >= pw || y >= ph) continue;
        const int off = y * pw + x;
        p.recon[planeAt + off] = uint8_t(pixel(i, off));
    }
    __syncwarp();
    coded = eob != 0;
    return coded ? type : AV1G_DCT_DCT;
}

__global__ void __launch_bounds__(128) residualKernel(ResidualPass p, int side) {
    extern __shared__ float pool[];
    const int pitch = p.f.aw / 8;
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int gx, gy;
    if (side == 16) {
        gx = slot % pitch;
        gy = slot / pitch;
    } else {
        // A larger square can be split into horizontal or vertical
        // quarters. Only the seven points on its top and left edges
        // can own a block whose longer side equals this pass's size.
        const int group = slot / 7, i = slot % 7;
        const int size = side / 8, cols = pitch / size;
        gx = (group % cols) * size + (i < 4 ? i * (size / 4) : 0);
        gy = (group / cols) * size + (i < 4 ? 0 : (i - 3) * (size / 4));
    }
    if (gx >= p.f.w8 || gy >= p.f.h8) return;
    const int idx = gy * pitch + gx;
    const int sz = p.grid[idx].log2, shape = p.grid[idx].part;
    if (!sz || max(16, 1 << sz) != side) return;
    Workspace s(pool, side);
    const int lw = sz - (shape == 2 ? 1 : shape == 4 ? 2 : 0);
    const int lh = sz - (shape == 1 ? 1 : shape == 3 ? 2 : 0);
    const int x0 = gx * 8, y0 = gy * 8;
    if ((x0 & ((1 << lw) - 1)) || (y0 & ((1 << lh) - 1))) return;
    if (p.intra && p.intra[idx]) return;
    const BlockInfo b = p.grid[idx];
    if (p.quant) {
        const LocalQuant &q = p.quant[(gy >> 3) * (pitch >> 3) + (gx >> 3)];
        p.qindex = q.qindex;
        p.lambda = q.lambda;
    }
    // At coarse quantization, opening an accepted skip to code a few
    // low-frequency levels spends bits better used by reference pictures.
    if (b.skip && p.qindex >= 248) return;
    const int split = b.txSplit;
    const int sx = split && lw >= lh ? split : 0, sy = split && lh >= lw ? split : 0;
    const int txw = lw - sx, txh = lh - sy;
    const int oldTop = b.txTypes & 15;
    int top = oldTop;
    bool nonzero = false;
    for (int k = 0; k < (1 << (sx + sy)); ++k) {
        const int x = x0 + ((k & ((1 << sx) - 1)) << txw);
        const int y = y0 + ((k >> sx) << txh);
        if (x >= p.f.w || y >= p.f.h) continue;
        const int id = (y >> 3) * pitch + (x >> 3);
        const int type = (p.grid[id].txTypes >> ((y & 4) * 2 + (x & 4))) & 15;
        bool nz;
        const int chosen = refineTransform(s, p, 0, x, y, txw, txh, type, split > 0, b.skip != 0, nz);
        if (!k) top = chosen;
        nonzero |= nz;
        if (type != chosen) {
            if (txw == 2 && txh == 2) {
                if (!laneId()) {
                    const int sh = (y & 4) * 2 + (x & 4);
                    p.grid[id].txTypes = uint16_t((p.grid[id].txTypes & ~(15 << sh)) | (chosen << sh));
                }
            } else {
                const int ww = max(1, 1 << txw >> 3), hh = max(1, 1 << txh >> 3);
                for (int i = laneId(); i < ww * hh; i += 32) {
                    const int u = (x >> 3) + i % ww, v = (y >> 3) + i / ww;
                    if (u < p.f.w8 && v < p.f.h8) p.grid[v * pitch + u].txTypes = uint16_t(chosen * 0x1111);
                }
            }
            __syncwarp();
        }
        __syncwarp();
    }
    const int chroma = transformSize(lw - 1, lh - 1);
    const int uv = pft2::interChromaType(top, chroma, p.reduced);
    const bool forceUv = uv != pft2::interChromaType(oldTop, chroma, p.reduced);
    // A changed top-left luma type can also change the implied chroma
    // transform. Rebuild both planes in that case. Otherwise keep their
    // accepted levels to retain color fidelity.
    if (!forceUv) {
        if (!nonzero && !b.skip) {
            const int stride = p.f.aw / 2, w = 1 << (lw - 1), h = 1 << (lh - 1);
            const size_t frame = size_t(p.f.aw) * p.f.ah;
            const auto *u = p.levels + frame + (y0 >> 1) * stride + (x0 >> 1);
            const auto *v = u + frame / 4;
            int any = 0;
            for (int i = laneId(); i < w * h; i += 32) {
                const int pos = (i / w) * stride + i % w;
                any |= u[pos] | v[pos];
            }
            nonzero = __any_sync(kAll, any != 0);
        }
    } else {
        for (int plane = 1; plane <= 2; ++plane) {
            bool nz;
            refineTransform(s, p, plane, x0 >> 1, y0 >> 1, lw - 1, lh - 1, uv, false, b.skip != 0, nz);
            nonzero |= nz;
            __syncwarp();
        }
    }
    if (int(b.skip) != int(!nonzero)) {
        const int ww = 1 << (lw - 3), hh = 1 << (lh - 3);
        for (int i = laneId(); i < ww * hh; i += 32) {
            const int x = gx + i % ww, y = gy + i / ww;
            if (x >= p.f.w8 || y >= p.f.h8) continue;
            BlockInfo &a = p.grid[y * pitch + x];
            a.skip = !nonzero;
            if (!nonzero) {
                a.txSplit = 0;
                a.txTypes = 0;
            }
        }
    }
}

}  // namespace

cudaError_t polishResidual(const ResidualPass &p, cudaStream_t stream) {
    for (int side = 16; side <= 64; side <<= 1) {
        const int count = side == 16 ? p.f.aw / 8 * p.f.h8
                                    : 7 * (p.f.aw / side) * ((p.f.h + side - 1) / side);
        const int warps = 64 / side;
        const size_t bytes = warps * Workspace::words(side) * sizeof(float);
        residualKernel<<<(count + warps - 1) / warps, warps * 32, bytes, stream>>>(p, side);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

}  // namespace pf
