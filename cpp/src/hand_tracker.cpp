#include "hand_tracker.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace gc {

namespace {

constexpr int PALM_IN = 192, HAND_IN = 224, N_ANCHORS = 2016;

double normalize_radians(double a) { return a - 2 * M_PI * std::floor((a + M_PI) / (2 * M_PI)); }

// rotation that makes the line from (x0,y0) to (x1,y1) point straight up (MediaPipe's target angle 90 degrees)
double upright_rotation(double x0, double y0, double x1, double y1) {
    return normalize_radians(M_PI / 2 - std::atan2(-(y1 - y0), x1 - x0));
}

// MediaPipe RectTransformationCalculator, in pixels, with square_long
RotRect transform(RotRect r, double scale, double shift_y) {
    double c = std::cos(r.rot), s = std::sin(r.rot);
    r.cx += -r.h * shift_y * s;   // shift along the rect's own "up" axis
    r.cy += r.h * shift_y * c;
    double side = std::max(r.w, r.h) * scale;
    r.w = r.h = side;
    return r;
}

// SSD anchors for the 192x192 palm model: strides 8 (24x24 grid, 2 per cell) and 16 (12x12, 6 per cell)
std::vector<std::pair<float, float>> make_anchors() {
    std::vector<std::pair<float, float>> a;
    for (auto [grid, per] : {std::pair{24, 2}, std::pair{12, 6}})
        for (int y = 0; y < grid; ++y)
            for (int x = 0; x < grid; ++x)
                for (int k = 0; k < per; ++k) a.emplace_back((x + 0.5f) / grid, (y + 0.5f) / grid);
    return a;
}

inline float sample(const Frame& f, double x, double y, int c) {
    // bilinear, edges repeated (MediaPipe crops with BORDER_REPLICATE)
    x = std::clamp(x, 0.0, f.w - 1.0);
    y = std::clamp(y, 0.0, f.h - 1.0);
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int x1 = std::min(x0 + 1, f.w - 1), y1 = std::min(y0 + 1, f.h - 1);
    double ax = x - x0, ay = y - y0;
    auto P = [&](int xx, int yy) { return f.rgb[(static_cast<size_t>(yy) * f.w + xx) * 3 + c]; };
    double top = P(x0, y0) * (1 - ax) + P(x1, y0) * ax, bot = P(x0, y1) * (1 - ax) + P(x1, y1) * ax;
    return static_cast<float>((top * (1 - ay) + bot * ay) / 255.0);
}

float sigmoid(float v) {
    v = std::clamp(v, -100.0f, 100.0f);
    return 1.0f / (1.0f + std::exp(-v));
}

}  // namespace

void warp_crop(const Frame& f, const RotRect& r, int size, std::vector<float>& out) {
    out.resize(static_cast<size_t>(size) * size * 3);
    double c = std::cos(r.rot), s = std::sin(r.rot);
    for (int v = 0; v < size; ++v)
        for (int u = 0; u < size; ++u) {
            double nx = (u + 0.5) / size - 0.5, ny = (v + 0.5) / size - 0.5;
            double px = r.cx + c * nx * r.w - s * ny * r.h - 0.5;   // -0.5: pixel centres
            double py = r.cy + s * nx * r.w + c * ny * r.h - 0.5;
            float* o = &out[(static_cast<size_t>(v) * size + u) * 3];
            for (int ch = 0; ch < 3; ++ch) o[ch] = sample(f, px, py, ch);
        }
}

RotRect rect_from_landmarks(const Pts& px) {
    // MediaPipe HandLandmarksToRectCalculator + RectTransformation(scale 2, shift_y -0.1)
    const int ids[] = {0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18};
    double x0 = px[0][0], y0 = px[0][1];
    double x1 = ((px[5][0] + px[13][0]) / 2 + px[9][0]) / 2;
    double y1 = ((px[5][1] + px[13][1]) / 2 + px[9][1]) / 2;
    double rot = upright_rotation(x0, y0, x1, y1);
    double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
    for (int i : ids) minx = std::min(minx, px[i][0]), maxx = std::max(maxx, px[i][0]),
                      miny = std::min(miny, px[i][1]), maxy = std::max(maxy, px[i][1]);
    double acx = (minx + maxx) / 2, acy = (miny + maxy) / 2;
    double rc = std::cos(-rot), rs = std::sin(-rot);
    double pminx = 1e18, pmaxx = -1e18, pminy = 1e18, pmaxy = -1e18;
    for (int i : ids) {
        double dx = px[i][0] - acx, dy = px[i][1] - acy;
        double qx = dx * rc - dy * rs, qy = dx * rs + dy * rc;
        pminx = std::min(pminx, qx), pmaxx = std::max(pmaxx, qx), pminy = std::min(pminy, qy), pmaxy = std::max(pmaxy, qy);
    }
    double pcx = (pminx + pmaxx) / 2, pcy = (pminy + pmaxy) / 2;
    double c = std::cos(rot), s = std::sin(rot);
    RotRect r{acx + pcx * c - pcy * s, acy + pcx * s + pcy * c, pmaxx - pminx, pmaxy - pminy, rot};
    return transform(r, 2.0, -0.1);
}

HandTracker::HandTracker(const std::string& palm_model, const std::string& hand_model, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "gesture-live"), mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    opts_.SetIntraOpNumThreads(threads);
    opts_.SetInterOpNumThreads(1);
    opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    try {
        palm_ = std::make_unique<Ort::Session>(env_, palm_model.c_str(), opts_);
        hand_ = std::make_unique<Ort::Session>(env_, hand_model.c_str(), opts_);
    } catch (const Ort::Exception& e) {
        throw std::runtime_error(std::string("can't load the hand models: ") + e.what());
    }
    anchors_ = make_anchors();
    if (static_cast<int>(anchors_.size()) != N_ANCHORS) throw std::logic_error("anchor count");
}

std::optional<RotRect> HandTracker::detect_palm(const Frame& f) {
    // letterbox the frame into 192x192 (keep aspect ratio, black bars)
    double scale = std::min(static_cast<double>(PALM_IN) / f.w, static_cast<double>(PALM_IN) / f.h);
    double padx = (PALM_IN - f.w * scale) / 2, pady = (PALM_IN - f.h * scale) / 2;
    palm_in_.assign(PALM_IN * PALM_IN * 3, 0.0f);
    for (int v = 0; v < PALM_IN; ++v) {
        double sy = (v + 0.5 - pady) / scale - 0.5;
        if (sy < -0.5 || sy > f.h - 0.5) continue;
        for (int u = 0; u < PALM_IN; ++u) {
            double sx = (u + 0.5 - padx) / scale - 0.5;
            if (sx < -0.5 || sx > f.w - 0.5) continue;
            float* o = &palm_in_[(static_cast<size_t>(v) * PALM_IN + u) * 3];
            for (int c = 0; c < 3; ++c) o[c] = sample(f, sx, sy, c);
        }
    }
    std::array<int64_t, 4> shape{1, PALM_IN, PALM_IN, 3};
    auto in = Ort::Value::CreateTensor<float>(mem_, palm_in_.data(), palm_in_.size(), shape.data(), 4);
    const char* in_names[] = {"input_1"};
    const char* out_names[] = {"Identity", "Identity_1"};
    auto out = palm_->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 2);
    const float* box = out[0].GetTensorData<float>();     // [2016, 18]: cx, cy, w, h, 7 keypoints
    const float* score = out[1].GetTensorData<float>();   // [2016, 1] logits

    // best palm, then average the boxes that overlap it (MediaPipe's weighted NMS) for a steadier box
    int best = -1;
    float best_s = 0;
    for (int i = 0; i < N_ANCHORS; ++i) {
        float s = sigmoid(score[i]);
        if (s >= min_detection && s > best_s) best_s = s, best = i;
    }
    if (best < 0) return std::nullopt;
    auto decode = [&](int i, double* d) {   // -> normalized (padded-square) cx, cy, w, h, kp0x, kp0y, kp2x, kp2y
        const float* b = box + i * 18;
        d[0] = b[0] / PALM_IN + anchors_[i].first;
        d[1] = b[1] / PALM_IN + anchors_[i].second;
        d[2] = b[2] / PALM_IN;
        d[3] = b[3] / PALM_IN;
        d[4] = b[4] / PALM_IN + anchors_[i].first;    // keypoint 0: wrist
        d[5] = b[5] / PALM_IN + anchors_[i].second;
        d[6] = b[8] / PALM_IN + anchors_[i].first;    // keypoint 2: middle finger knuckle
        d[7] = b[9] / PALM_IN + anchors_[i].second;
    };
    double bd[8], acc[8] = {0}, wsum = 0;
    decode(best, bd);
    auto iou = [](const double* a, const double* b) {
        double ix = std::max(0.0, std::min(a[0] + a[2] / 2, b[0] + b[2] / 2) - std::max(a[0] - a[2] / 2, b[0] - b[2] / 2));
        double iy = std::max(0.0, std::min(a[1] + a[3] / 2, b[1] + b[3] / 2) - std::max(a[1] - a[3] / 2, b[1] - b[3] / 2));
        double inter = ix * iy, uni = a[2] * a[3] + b[2] * b[3] - inter;
        return uni > 0 ? inter / uni : 0.0;
    };
    for (int i = 0; i < N_ANCHORS; ++i) {
        float s = sigmoid(score[i]);
        if (s < min_detection) continue;
        double d[8];
        decode(i, d);
        if (iou(bd, d) < 0.3) continue;
        for (int k = 0; k < 8; ++k) acc[k] += d[k] * s;
        wsum += s;
    }
    for (auto& v : acc) v /= wsum;
    // padded-square normalized -> frame pixels
    auto X = [&](double n) { return (n * PALM_IN - padx) / scale; };
    auto Y = [&](double n) { return (n * PALM_IN - pady) / scale; };
    double rot = upright_rotation(X(acc[4]), Y(acc[5]), X(acc[6]), Y(acc[7]));
    RotRect r{X(acc[0]), Y(acc[1]), acc[2] * PALM_IN / scale, acc[3] * PALM_IN / scale, rot};
    return transform(r, 2.6, -0.5);   // palm box -> whole-hand box (MediaPipe's numbers)
}

std::optional<Hand> HandTracker::landmarks(const Frame& f, const RotRect& r) {
    warp_crop(f, r, HAND_IN, hand_in_);
    std::array<int64_t, 4> shape{1, HAND_IN, HAND_IN, 3};
    auto in = Ort::Value::CreateTensor<float>(mem_, hand_in_.data(), hand_in_.size(), shape.data(), 4);
    const char* in_names[] = {"input_1"};
    const char* out_names[] = {"Identity", "Identity_1", "Identity_2"};
    auto out = hand_->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 3);
    const float* lm = out[0].GetTensorData<float>();
    float presence = out[1].GetTensorData<float>()[0];
    float right = out[2].GetTensorData<float>()[0];
    if (presence < 0 || presence > 1) presence = sigmoid(presence);   // some exports keep logits
    if (right < 0 || right > 1) right = sigmoid(right);
    if (presence < min_presence) return std::nullopt;
    Hand h;
    h.presence = presence;
    h.left = (right <= 0.5) != flip_handedness;
    double c = std::cos(r.rot), s = std::sin(r.rot);
    for (int i = 0; i < 21; ++i) {
        double nx = lm[i * 3] / HAND_IN - 0.5, ny = lm[i * 3 + 1] / HAND_IN - 0.5;
        double px = r.cx + c * nx * r.w - s * ny * r.h;
        double py = r.cy + s * nx * r.w + c * ny * r.h;
        h.pts[i] = {px / f.w, py / f.h, lm[i * 3 + 2] / HAND_IN * r.w / f.w};
    }
    return h;
}

std::optional<Hand> HandTracker::process(const Frame& f) {
    bool detected = false;
    if (!roi_) {
        roi_ = detect_palm(f);
        detected = true;
        if (!roi_) return std::nullopt;
    }
    auto h = landmarks(f, *roi_);
    if (!h && !detected) {   // lost the tracked hand: look for a palm again in this same frame
        roi_ = detect_palm(f);
        detected = true;
        if (roi_) h = landmarks(f, *roi_);
    }
    if (!h) {
        roi_.reset();
        return std::nullopt;
    }
    h->detected = detected;
    Pts px;
    for (int i = 0; i < 21; ++i) px[i] = {h->pts[i][0] * f.w, h->pts[i][1] * f.h, 0};
    roi_ = rect_from_landmarks(px);
    return h;
}

}  // namespace gc
