// Hand landmarks: 21 points (x, y in 0..1 of the mirrored frame, z relative depth),
// the features the classifier sees, and the hand-written rules.
// A line-for-line port of gesture_control/landmarks.py and rules.py; golden tests keep them equal.
#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace gc {

struct V2 {
    double x = 0, y = 0;
};
inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.y + b.y}; }
inline double norm(V2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }   // same rounding as numpy

using Pts = std::array<std::array<double, 3>, 21>;

constexpr int WRIST = 0;
constexpr int THUMB[4] = {1, 2, 3, 4};      // CMC, MCP, IP, TIP
constexpr int INDEX[4] = {5, 6, 7, 8};      // MCP, PIP, DIP, TIP
constexpr int MIDDLE[4] = {9, 10, 11, 12};
constexpr int RING[4] = {13, 14, 15, 16};
constexpr int PINKY[4] = {17, 18, 19, 20};
constexpr int N_FEATURES = 63;
constexpr int N_MODEL_INPUT = 78;           // 63 coordinates + 15 measurements

// built-in gestures; anything else the classifier says is a custom gesture
bool is_builtin(const std::string& label);

inline V2 xy(const Pts& p, int i) { return {p[i][0], p[i][1]}; }

double palm_size(const Pts& p);
std::array<double, N_FEATURES> features(const Pts& p, bool left_hand);
std::array<double, N_MODEL_INPUT> model_input(const std::array<double, N_FEATURES>& feat);
double pinch_distance(const Pts& p);
V2 pinch_point(const Pts& p);

namespace rules {
constexpr double PINCH_MAX = 0.35;
constexpr double EXTEND_RATIO = 1.15;
struct Extended {
    bool index, middle, ring, pinky;
};
Extended extended(const Pts& p);
bool index_open(const Pts& p);
std::string classify(const Pts& p);
}  // namespace rules

}  // namespace gc
