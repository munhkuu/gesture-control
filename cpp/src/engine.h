// The gesture state machine: per-frame labels and landmarks in, actions out.
// Port of gesture_control/engine.py. Pure logic: no camera, no OS calls.
#pragma once

#include <cmath>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "landmarks.h"
#include "settings.h"

namespace gc {

struct Event {
    std::string kind;   // move | click | scroll | swipe_left | swipe_right | open_palm | toggle | <custom>
    double dx = 0, dy = 0;
    int ticks = 0;
    bool enabled = true;
    double t = 0;       // frame time the event came from
};

// One Euro filter (Casiez et al. 2012) over a small vector; port of filters.py.
class OneEuro {
public:
    OneEuro(double min_cutoff, double beta, double d_cutoff = 1.0)
        : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {}
    void reset() { has_ = false; }
    std::vector<double> operator()(const std::vector<double>& x, double t);

private:
    static double alpha(double cutoff, double dt) {
        double tau = 1.0 / (2 * M_PI * cutoff);
        return 1.0 / (1.0 + tau / dt);
    }
    double min_cutoff_, beta_, d_cutoff_;
    bool has_ = false;
    std::vector<double> x_, dx_;
    double t_ = 0;
};

class Engine {
public:
    explicit Engine(Settings s = {});
    // label empty = no hand in view (pts ignored)
    std::vector<Event> update(double t, const std::optional<std::string>& label, const Pts* pts);

    bool enabled = true;
    std::optional<std::string> stable;
    std::string last_pinch;     // why the last pinch did or didn't click

private:
    void reset_gesture_state();
    std::vector<Event> tap(double t, const Pts& p);
    std::vector<Event> pinch(double t, const Pts& p);
    std::vector<Event> scroll(double t, const Pts& p);
    std::vector<Event> hold(double t, const Pts& p, const std::string& kind, double hold_s);
    std::vector<Event> swipe(double t, const Pts& p);

    Settings s_;
    struct Run {
        std::optional<std::string> label;
        double start = 0, last = 0;
        int n = 0;
    } run_;
    double stable_since_ = 0;
    OneEuro cursor_{1.2, 8.0}, scroll_f_{1.5, 4.0};
    struct WP {
        double t, x, y;
    };
    std::deque<WP> wrist_hist_;
    double last_swipe_ = -1e9;
    // tap (click) detector
    bool tap_active_ = false;
    double tap_t0_ = 0, tap_last_open_ = -1e9, tap_move_ = 0;
    V2 tap_origin_;
    int tap_frames_ = 0;
    // pinch -> cursor
    bool pinch_active_ = false, pinch_moved_ = false;
    V2 pinch_origin_, pinch_last_;
    double pinch_max_move_ = 0;
    // scroll
    bool scroll_has_last_ = false;
    double scroll_last_ = 0, scroll_acc_ = 0;
    // hold (open palm, custom)
    bool palm_active_ = false, palm_fired_ = false;
    double palm_t0_ = 0;
    V2 palm_origin_;
    bool fist_fired_ = false;
};

}  // namespace gc
