// tests/vision/gemma4v_golden.cpp - the gemma4v device tower against its scalar
// reference (gufo tests/vision_encoder_test.cpp's shape: a 144x96 deterministic
// texture, 54 patches -> 6 soft rows, per-stage relative RMS within gufo's limits:
// 1e-5 for the FP32 patch embedding, 1e-2 after the binary16 GEMMs).  Reads the
// sidecar named by TALUS_GEMMA4_MMPROJ; skips (77) without.
#include "gemma4v.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace strata_vit::g4v;
using strata_vit::Gguf;
using strata_vit::ImageU8;

namespace {

int Fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = std::getenv("TALUS_GEMMA4_MMPROJ");
    if ((path == nullptr || *path == '\0') && argc > 1)
        path = argv[1];
    if (path == nullptr || *path == '\0') {
        std::cerr << "SKIP: set TALUS_GEMMA4_MMPROJ\n";
        return 77;
    }
    std::string err;
    Gguf gg;
    if (!gg.open(path, err))
        return Fail("open: " + err);
    uint32_t width = 0;
    if (!gg.get_u32("clip.vision.projection_dim", width))
        return Fail("no projection_dim");
    Weights w;
    if (!weights_resolve(gg, width, w, err))
        return Fail("resolve: " + err);

    // 144x96: 54 patches, 6 soft tokens; deterministic texture (gufo's test).
    ImageU8 image{144, 96, std::vector<uint8_t>(144 * 96 * 3)};
    for (size_t i = 0; i < image.rgb.size(); ++i)
        image.rgb[i] = (uint8_t)((i * 2654435761U) >> 24);

    std::map<std::string, std::vector<float>> expected;
    try {
        reference_encode(w, image, [&](std::string_view stage, std::span<const float> data) {
            expected.emplace(std::string(stage),
                             std::vector<float>(data.begin(), data.end()));
        });
    } catch (const std::exception& e) {
        return Fail(std::string("reference: ") + e.what());
    }

    Gpu* gpu = gpu_load(path, width, err);
    if (!gpu)
        return Fail("gpu_load: " + err);
    std::vector<float> rows(6 * width);
    size_t seen = 0;
    const bool ok = gpu_encode(
        gpu, image, rows.data(), rows.size() / width, err,
        [&](std::string_view stage, std::span<const float> data) {
            const auto it = expected.find(std::string(stage));
            if (it == expected.end() || it->second.size() != data.size()) {
                std::cerr << "FAIL: " << stage << ": size\n";
                exit(1);
            }
            double sq = 0, norm = 0;
            for (size_t i = 0; i < data.size(); ++i) {
                sq += ((double) data[i] - it->second[i]) * ((double) data[i] - it->second[i]);
                norm += (double) it->second[i] * it->second[i];
            }
            const double relative = std::sqrt(sq / (norm > 0 ? norm : 1));
            const double limit = stage == "patch" ? 1e-5 : 1e-2;
            std::cout << stage << " rel rms " << relative << '\n';
            if (!(relative < limit)) {
                std::cerr << "FAIL: " << stage << " diverges\n";
                exit(1);
            }
            ++seen;
        });
    gpu_destroy(gpu);
    if (!ok)
        return Fail("encode: " + err);
    if (seen != expected.size())
        return Fail("encoder skipped stages");
    // The final stage is the shipped rows; compare them once more outside the hook.
    const auto& emb = expected["embedding"];
    double sq = 0, norm = 0;
    for (size_t i = 0; i < emb.size(); ++i) {
        sq += ((double) rows[i] - emb[i]) * ((double) rows[i] - emb[i]);
        norm += (double) emb[i] * emb[i];
    }
    std::cout << "rows rel rms " << std::sqrt(sq / norm) << '\n';
    if (!(std::sqrt(sq / norm) < 1e-2))
        return Fail("embedding diverges");
    std::cout << "gemma4v golden PASS (" << expected.size() << " stages)\n";
    return 0;
}