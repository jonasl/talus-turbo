// q8p_smoke.cpp: the owned packed-Q8 copies of #6, standalone. Packs a synthetic Q8_0 matrix the way the MTP
// drafter does, checks the packed path's outputs bitwise against the plain ones at 1..4 columns, unpacks, and
// re-checks the plain path is back. With STRATA_Q8P_SELFTEST=1 the library's own bind-time selftest also runs
// inside the pack. Exit 0 clean.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <utility>
#include "strata/kernels/native_mmvq.hpp"

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("STRATA_Q8_PACKED", "1", 1);
    if (const char* v = getenv("Q8P_ST")) setenv("STRATA_Q8P_SELFTEST", v, 1);
    cudaStream_t cs;
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    uint64_t r = 9876543219876ull;

    int fails = 0;
    // The gate's live served set: the three bound drafter copies, the declined classes (which must
    // decline, not corrupt), and the drafter's shared-expert classes whether they ride the main model's
    // registry entries or get packed here. n_ff 5120/10240 both, whichever way the geometry resolves.
    for (const auto sh : std::vector<std::pair<int, int>>{{2048, 768},    {2560, 2560},   {2560, 12288},
                                                           {2560, 5120},   {2560, 10240}, {5120, 2560},
                                                           {10240, 2560}, {2560, 1024}}) {
        const int n_in = sh.first, n_out = sh.second;
        // Q8_0 weight blocks: half d at 0, 32 int8 codes after. Valid halves: NaN makes bitwise compare ambiguous.
        std::vector<uint8_t> h(std::size_t(n_in / 32) * n_out * 34);
        for (std::size_t b = 0; b < h.size(); b += 34) {
            _Float16 d(0.001f + float(r % 999) * 1e-4f);
            std::memcpy(&h[b], &d, 2);
            for (int q = 0; q < 32; ++q) {
                r = r * 6364136223846793005ull + 1442695040888963407ull;
                h[b + 2 + q] = uint8_t((r >> 33) & 255u);
            }
        }
        // Q8_1 activation blocks, four columns' worth: half2 ds (scale at 0, zero min-offset at 2), codes after.
        std::vector<uint8_t> hx(std::size_t(4) * (n_in / 32) * 36);
        for (std::size_t b = 0; b < hx.size(); b += 36) {
            _Float16 d(0.02f + float(r % 77) * 1e-3f);
            std::memcpy(&hx[b], &d, 2);
            for (int q = 0; q < 32; ++q) {
                r = r * 286293355577794678ull;
                hx[b + 4 + q] = uint8_t((r >> 33) & 255u);
            }
        }
        void *w = nullptr, *x = nullptr;
        float* dy = nullptr;
        cudaMalloc(&w, h.size());
        cudaMalloc(&x, hx.size());
        cudaMalloc(&dy, std::size_t(4) * n_out * 4);
        cudaMemcpy(w, h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice);

        std::vector<float> a(std::size_t(4) * n_out), b(std::size_t(4) * n_out);
        const auto grab = [&](std::vector<float>& dst) {
            cudaStreamSynchronize(cs);
            cudaMemcpy(dst.data(), dy, dst.size() * 4, cudaMemcpyDeviceToHost);
        };
        const auto run = [&](int nc) {   // the multi-column entry point: the registry serves  2..4 when packed
            strata::kernels::native_mmvq(8, w, x, dy, n_in, n_out, nc, cs);
            cudaStreamSynchronize(cs);
            cudaMemcpy(b.data(), dy, b.size() * 4, cudaMemcpyDeviceToHost);
        };
        run(1); run(2); run(3); run(4);
        a = b;
        const bool packed = strata::kernels::native_q8_0_pack(w, n_in, n_out, "smoke");
        const bool elig = strata::kernels::native_q8_0_packed_eligible(n_in, n_out);
        std::printf("pack %dx%d: %s%s\n", n_out, n_in, packed ? "packed" : "declined",
                    elig ? "" : " (the eligibility rule's own call: declined)");
        if (packed != elig) { ++fails; }   // pack must pack exactly what the eligibility rule permits
        else {
            run(1); run(2); run(3); run(4);
            const bool bit = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
            std::printf("  packed vs plain, 1..4 columns: %s\n", bit ? "bitwise equal" : "DIFFER");
            if (!bit) ++fails;
        }
        strata::kernels::native_q8_0_unpack(w);
        std::fill(b.begin(), b.end(), 0.f);
        run(1); run(2); run(3); run(4);
        const bool back = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        std::printf("  after unpack, plain again: %s\n", back ? "bitwise equal" : "DIFFER");
        if (!back) ++fails;
        cudaFree(w); cudaFree(x); cudaFree(dy);
    }
    std::printf("q8p_smoke: %s\n", fails ? "FAILED" : "clean");
    return fails ? 1 : 0;
}
