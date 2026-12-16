// src/vision/gemma4v/gemma4v_ref.cpp - the scalar golden of the gemma4v tower
// (gufo vision/reference.cpp, verbatim arithmetic: weights widened to FP32, every
// reduction accumulated in double, quadratic attention).  Used by the self-test to
// pin the device kernels stage for stage; far too slow to serve.
#include "gemma4v.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace strata_vit::g4v {
namespace {

/// BF16 bytes as stored to float, one value.
inline float bf16(uint16_t b) { return gguf_bf16_to_f32(b); }

/// out[r][o] = sum_i W[o][i] * x[r][i]; W is [out][in] row-major (in contiguous).
std::vector<float> MatMul(const float* w, size_t in, size_t out_w,
                          const std::vector<float>& x, size_t rows) {
    std::vector<float> out(rows * out_w);
    for (size_t o = 0; o < out_w; ++o) {
        for (size_t r = 0; r < rows; ++r) {
            double sum = 0;
            for (size_t i = 0; i < in; ++i) {
                sum += (double) w[o * in + i] * x[r * in + i];
            }
            out[r * out_w + o] = (float) sum;
        }
    }
    return out;
}

/// RMS-normalizes each `width` group; `weight` may be empty.
void RmsNorm(float* x, size_t groups, size_t width, const std::vector<float>& weight) {
    for (size_t g = 0; g < groups; ++g) {
        float* row = x + g * width;
        double sum = 0;
        for (size_t i = 0; i < width; ++i) {
            sum += (double) row[i] * row[i];
        }
        const double scale = 1.0 / std::sqrt(sum / width + kEps);
        for (size_t i = 0; i < width; ++i) {
            row[i] = (float)(row[i] * scale * (weight.empty() ? 1.0 : weight[i]));
        }
    }
}

/// NEOX rotation of each half of every head: dims [0,36) by column,
/// [36,72) by row, each as pairs (i, i+18).
void Rope(float* x, size_t count, uint32_t columns) {
    constexpr uint32_t kHalf = kHeadDim / 2;
    constexpr uint32_t kPairs = kHalf / 2;
    for (size_t t = 0; t < count; ++t) {
        const double position[2] = {(double)(t % columns), (double)(t / columns)};
        for (uint32_t h = 0; h < kHeads; ++h) {
            for (uint32_t part = 0; part < 2; ++part) {
                float* base = x + t * kHidden + h * kHeadDim + part * kHalf;
                for (uint32_t i = 0; i < kPairs; ++i) {
                    const double angle =
                        position[part] * std::pow((double) kRopeTheta, -2.0 * i / (double) kHalf);
                    const double c = std::cos(angle), s = std::sin(angle);
                    const double a = base[i], b = base[i + kPairs];
                    base[i] = (float)(a * c - b * s);
                    base[i + kPairs] = (float)(b * c + a * s);
                }
            }
        }
    }
}

/// A BF16 layer matrix widened once per encode.
std::vector<float> Widen(const std::vector<uint16_t>& b) {
    std::vector<float> out(b.size());
    for (size_t i = 0; i < b.size(); ++i)
        out[i] = bf16(b[i]);
    return out;
}

}  // namespace

std::vector<float> reference_encode(
    const Weights& w, const ImageU8& image,
    const std::function<void(std::string_view, std::span<const float>)>& observer) {
    if (image.w == 0 || image.h == 0 || image.w % (int) kSideMultiple != 0 ||
        image.h % (int) kSideMultiple != 0 ||
        image.rgb.size() != (size_t) image.w * image.h * 3) {
        throw std::invalid_argument("vision reference needs a resized RGB image");
    }
    const uint32_t columns = (uint32_t) image.w / kPatchSize;
    const uint32_t patch_rows = (uint32_t) image.h / kPatchSize;
    const size_t count = (size_t) columns * patch_rows;
    if (columns > kPositions || patch_rows > kPositions) {
        throw std::invalid_argument("image exceeds the position tables");
    }
    const auto observe = [&](std::string_view stage, const std::vector<float>& data) {
        if (observer)
            observer(stage, std::span<const float>(data));
    };

    // Patches in 2*(v/255)-1, ordered channel, row, column like the kernel.
    std::vector<float> patches(count * kPatchValues);
    for (size_t t = 0; t < count; ++t) {
        const size_t px = (t % columns) * kPatchSize;
        const size_t py = (t / columns) * kPatchSize;
        for (uint32_t c = 0; c < 3; ++c) {
            for (uint32_t y = 0; y < kPatchSize; ++y) {
                for (uint32_t x = 0; x < kPatchSize; ++x) {
                    const auto value = image.rgb[((py + y) * (size_t) image.w + px + x) * 3 + c];
                    patches[t * kPatchValues + (c * kPatchSize + y) * kPatchSize + x] =
                        2.0F * ((float) value / 255.0F) - 1.0F;
                }
            }
        }
    }
    auto h = MatMul(w.patch.data(), kPatchValues, kHidden, patches, count);
    for (size_t t = 0; t < count; ++t) {
        const size_t x = t % columns, y = t / columns;
        for (uint32_t d = 0; d < kHidden; ++d) {
            h[t * kHidden + d] += w.position[x * kHidden + d] +
                                  w.position[(kPositions + y) * kHidden + d];
        }
    }
    observe("patch", h);

    for (uint32_t l = 0; l < kLayers; ++l) {
        const LayerWeights& L = w.layers[l];
        auto a = h;
        RmsNorm(a.data(), count, kHidden, L.ln1);
        auto qf = Widen(L.q), kf = Widen(L.k), vf = Widen(L.v);
        auto q = MatMul(qf.data(), kHidden, kHidden, a, count);
        auto k = MatMul(kf.data(), kHidden, kHidden, a, count);
        auto v = MatMul(vf.data(), kHidden, kHidden, a, count);
        RmsNorm(q.data(), count * kHeads, kHeadDim, L.q_norm);
        RmsNorm(k.data(), count * kHeads, kHeadDim, L.k_norm);
        RmsNorm(v.data(), count * kHeads, kHeadDim, {});
        Rope(q.data(), count, columns);
        Rope(k.data(), count, columns);
        std::vector<float> attention(count * kHidden);
        {
            std::vector<double> scores(count);
            for (size_t job = 0; job < count * kHeads; ++job) {
                const size_t t = job / kHeads, head = job % kHeads;
                const float* qt = &q[t * kHidden + head * kHeadDim];
                double maximum = -INFINITY;
                for (size_t s = 0; s < count; ++s) {
                    const float* ks = &k[s * kHidden + head * kHeadDim];
                    double dot = 0;
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        dot += (double) qt[d] * ks[d];
                    }
                    scores[s] = dot;  // scale 1.0
                    maximum = std::max(maximum, dot);
                }
                double sum = 0;
                for (auto& score : scores) {
                    score = std::exp(score - maximum);
                    sum += score;
                }
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    double value = 0;
                    for (size_t s = 0; s < count; ++s) {
                        value += scores[s] * v[s * kHidden + head * kHeadDim + d];
                    }
                    attention[t * kHidden + head * kHeadDim + d] = (float)(value / sum);
                }
            }
        }
        auto of = Widen(L.out);
        auto o = MatMul(of.data(), kHidden, kHidden, attention, count);
        RmsNorm(o.data(), count, kHidden, L.attn_post_norm);
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] += o[i];
        }
        auto b = h;
        RmsNorm(b.data(), count, kHidden, L.ln2);
        auto gf = Widen(L.gate), uf = Widen(L.up);
        // gate/up are [kHidden][kFfn] as stored: in = hidden, out = ffn.
        auto gate = MatMul(gf.data(), kHidden, kFfn, b, count);
        const auto up = MatMul(uf.data(), kHidden, kFfn, b, count);
        for (size_t i = 0; i < gate.size(); ++i) {
            const double x = gate[i];
            const double gelu =
                0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
            gate[i] = (float)(gelu * up[i]);
        }
        auto df = Widen(L.down);
        // down is [kFfn][kHidden]: in = ffn, out = hidden.
        auto down = MatMul(df.data(), kFfn, kHidden, gate, count);
        RmsNorm(down.data(), count, kHidden, L.ffn_post_norm);
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] += down[i];
        }
        observe("layer" + std::to_string(l), h);
    }

    const uint32_t pooled_columns = columns / kPoolSize;
    const uint32_t pooled_rows = patch_rows / kPoolSize;
    const size_t rows = (size_t) pooled_columns * pooled_rows;
    std::vector<float> pooled(rows * kHidden);
    for (size_t r = 0; r < rows; ++r) {
        const size_t px = (r % pooled_columns) * kPoolSize;
        const size_t py = (r / pooled_columns) * kPoolSize;
        for (uint32_t d = 0; d < kHidden; ++d) {
            double sum = 0;
            for (uint32_t y = 0; y < kPoolSize; ++y) {
                for (uint32_t x = 0; x < kPoolSize; ++x) {
                    sum += h[((py + y) * (size_t) columns + px + x) * kHidden + d];
                }
            }
            pooled[r * kHidden + d] =
                (float)(sum / (kPoolSize * kPoolSize) * std::sqrt((double) kHidden));
        }
    }
    observe("pooled", pooled);
    for (size_t i = 0; i < pooled.size(); ++i) {
        pooled[i] = (pooled[i] - w.std_bias[i % kHidden]) * w.std_scale[i % kHidden];
    }
    RmsNorm(pooled.data(), rows, kHidden, {});
    auto pf = Widen(w.projection);
    auto embedding = MatMul(pf.data(), kHidden, w.output_width, pooled, rows);
    observe("embedding", embedding);
    return embedding;
}

}  // namespace strata_vit::g4v