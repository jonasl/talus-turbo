// src/vision/gemma4v/tk_gemma4v.cpp - see tk_gemma4v.h.  The thinnest C wall over
// the gemma4v tower: it owns the handle, times the prep/tower split of the last
// encode, and passes everything else through to strata_vit::g4v.
#include "tk_gemma4v.h"

#include "gemma4v.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

namespace {
double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
void say(char* err, size_t errlen, const std::string& msg) {
    if (err && errlen) std::snprintf(err, errlen, "%s", msg.c_str());
}
}  // namespace

struct tk_gemma4v {
    strata_vit::g4v::Gpu* gpu = nullptr;  // Gpu is incomplete here; gpu_destroy owns it
    double last_prep_ms = -1.0;
    double last_tower_ms = -1.0;
};

extern "C" tk_gemma4v_t* tk_gemma4v_load(const char* mmproj, long output_width, char* err,
                                         size_t errlen) {
    if (!mmproj || !*mmproj) {
        say(err, errlen, "gemma4v: no mmproj path");
        return nullptr;
    }
    if (output_width <= 0) {
        say(err, errlen, "gemma4v: no output width");
        return nullptr;
    }
    std::string why;
    strata_vit::g4v::Gpu* gpu =
        strata_vit::g4v::gpu_load(mmproj, (uint32_t) output_width, why);
    if (!gpu) {
        say(err, errlen, "gemma4v: " + why);
        return nullptr;
    }
    auto t = std::make_unique<tk_gemma4v>();
    t->gpu = gpu;
    return t.release();
}

extern "C" int tk_gemma4v_grid(const tk_gemma4v_t* t, int w, int h, long soft_tokens,
                               int* out_w, int* out_h) {
    if (!t || !out_w || !out_h)
        return -1;
    int pw = 0, ph = 0;
    if (!strata_vit::g4v::resized_size(w, h, (uint32_t) soft_tokens, pw, ph))
        return -1;
    *out_w = pw;
    *out_h = ph;
    return 0;
}

extern "C" long tk_gemma4v_encode(tk_gemma4v_t* t, const uint8_t* bytes, long n,
                                  float* rows_out, long cap_rows, long soft_tokens,
                                  char* err, size_t errlen) {
    if (!t || !bytes || n <= 0 || !rows_out || cap_rows <= 0 || soft_tokens <= 0) {
        say(err, errlen, "gemma4v: null or empty encode request");
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    strata_vit::ImageU8 image;
    std::string why;
    if (!strata_vit::g4v::prepare(bytes, (size_t) n, (uint32_t) soft_tokens, image, why)) {
        t->last_prep_ms = -1.0;
        t->last_tower_ms = -1.0;
        say(err, errlen, "gemma4v: " + why);
        return -1;
    }
    t->last_prep_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    if (!strata_vit::g4v::gpu_encode(t->gpu, image, rows_out, (size_t) cap_rows, why)) {
        t->last_prep_ms = -1.0;
        t->last_tower_ms = -1.0;
        say(err, errlen, "gemma4v: " + why);
        return -1;
    }
    t->last_tower_ms = ms_since(t1);
    const int pooled_w = image.w / (int) strata_vit::g4v::kPatchSize;
    const int pooled_h = image.h / (int) strata_vit::g4v::kPatchSize;
    return (long)(pooled_w / 3) * (long)(pooled_h / 3);
}

extern "C" void tk_gemma4v_last_phase_ms(const tk_gemma4v_t* t, double* prep_ms,
                                         double* tower_ms) {
    if (prep_ms)
        *prep_ms = t ? t->last_prep_ms : -1.0;
    if (tower_ms)
        *tower_ms = t ? t->last_tower_ms : -1.0;
}

extern "C" size_t tk_gemma4v_resident(const tk_gemma4v_t* t) {
    return t ? strata_vit::g4v::gpu_resident_bytes(t->gpu) : 0;
}

extern "C" void tk_gemma4v_destroy(tk_gemma4v_t* t) {
    if (!t)
        return;
    strata_vit::g4v::gpu_destroy(t->gpu);
    delete t;
}