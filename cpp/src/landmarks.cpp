#include "landmarks.h"

#include <algorithm>

namespace gc {

bool is_builtin(const std::string& l) {
    return l == "pinch" || l == "two_finger" || l == "open_palm" || l == "fist" || l == "none";
}

double palm_size(const Pts& p) {
    double d = norm(xy(p, MIDDLE[0]) - xy(p, WRIST));
    return d != 0.0 ? d : 1e-6;
}

std::array<double, N_FEATURES> features(const Pts& p, bool left_hand) {
    // wrist to the origin, palm size = 1, left hands mirrored onto right hands
    std::array<double, N_FEATURES> out{};
    double s = palm_size(p);
    for (int i = 0; i < 21; ++i)
        for (int c = 0; c < 3; ++c) out[i * 3 + c] = (p[i][c] - p[WRIST][c]) / s;
    if (left_hand)
        for (int i = 0; i < 21; ++i) out[i * 3] = -out[i * 3];
    return out;
}

std::array<double, N_MODEL_INPUT> model_input(const std::array<double, N_FEATURES>& f) {
    std::array<double, N_MODEL_INPUT> out{};
    std::copy(f.begin(), f.end(), out.begin());
    auto P = [&](int i) { return V2{f[i * 3], f[i * 3 + 1]}; };
    const int* fingers[5] = {THUMB, INDEX, MIDDLE, RING, PINKY};
    int k = N_FEATURES;
    for (auto fg : fingers)   // how straight: tip-to-wrist / middle-joint-to-wrist (wrist is the origin)
        out[k++] = norm(P(fg[3])) / std::max(norm(P(fg[1])), 1e-6);
    const int tips[5] = {THUMB[3], INDEX[3], MIDDLE[3], RING[3], PINKY[3]};
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) out[k++] = norm(P(tips[i]) - P(tips[j]));
    return out;
}

double pinch_distance(const Pts& p) { return norm(xy(p, THUMB[3]) - xy(p, INDEX[3])) / palm_size(p); }

V2 pinch_point(const Pts& p) {
    // palm centre (wrist + 4 knuckles): stays still while the fingers pinch
    const int ids[5] = {WRIST, INDEX[0], MIDDLE[0], RING[0], PINKY[0]};
    double sx = 0, sy = 0;
    for (int i : ids) sx += p[i][0], sy += p[i][1];
    return {sx / 5, sy / 5};
}

namespace rules {

static bool ext(const Pts& p, const int* f) {
    V2 w = xy(p, WRIST);
    return norm(xy(p, f[3]) - w) > EXTEND_RATIO * norm(xy(p, f[1]) - w);
}

Extended extended(const Pts& p) { return {ext(p, INDEX), ext(p, MIDDLE), ext(p, RING), ext(p, PINKY)}; }

bool index_open(const Pts& p) {
    V2 w = xy(p, WRIST);
    return norm(xy(p, INDEX[3]) - w) > norm(xy(p, INDEX[0]) - w);
}

std::string classify(const Pts& p) {
    Extended e = extended(p);
    int n_up = e.index + e.middle + e.ring + e.pinky;
    int others_up = e.middle + e.ring + e.pinky;
    // pinch = OK sign: thumb + index touching and at least 2 of the other 3 fingers up
    if (pinch_distance(p) < PINCH_MAX && index_open(p) && others_up >= 2) return "pinch";
    if (n_up == 0) return "fist";
    if (e.index && e.middle && !e.ring && !e.pinky) return "two_finger";
    if (n_up == 4) return "open_palm";
    return "none";
}

}  // namespace rules
}  // namespace gc
