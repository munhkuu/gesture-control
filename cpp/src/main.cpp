// gesture-live: the live part of gesture control in C++ (camera -> hand -> gesture -> desktop).
// Training, recording and custom gestures stay in Python; this reads their files:
//   config.toml, models/gesture_clf.gcm (gesture-control export-cpp), cpp/models/*.onnx
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <spawn.h>

#include "actions.h"
#include "camera.h"
#include "classifier.h"
#include "engine.h"
#include "hand_tracker.h"
#include "settings.h"

namespace fs = std::filesystem;
using namespace gc;
extern char** environ;

namespace {

std::atomic<bool> g_stop{false}, g_oops{false};

const char* USAGE = R"(gesture-live: control the desktop with hand gestures (C++ live program)

  gesture-live                    control the desktop
  gesture-live --dry-run          only print what it would do
  gesture-live --profile slides   use another action profile from config.toml
  gesture-live --seconds 30       stop after 30 s
  gesture-live --rules            ignore the trained model, use the hand-written rules
  gesture-live --check 90         save 90 frames + landmarks to logs/check/ (compare with MediaPipe)

Options: --camera /dev/video0  --threads 2  --root DIR  --flip-handedness
Ctrl+C quits. Oops (last action was a mistake): gesture-control oops, or Super+Z.
)";

std::string iso_now(bool ms) {
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    tm lt;
    localtime_r(&ts.tv_sec, &lt);
    char base[32], off[8], out[48];
    strftime(base, sizeof base, "%Y-%m-%dT%H:%M:%S", &lt);
    strftime(off, sizeof off, "%z", &lt);   // +0900 -> +09:00
    std::string o(off);
    if (o.size() == 5) o = o.substr(0, 3) + ":" + o.substr(3);
    if (ms) std::snprintf(out, sizeof out, "%s.%03ld%s", base, ts.tv_nsec / 1000000, o.c_str());
    else std::snprintf(out, sizeof out, "%s%s", base, o.c_str());
    return out;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += c;
        else if (static_cast<unsigned char>(c) < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else o += c;
    }
    return o + "\"";
}

fs::path find_root(const std::string& given) {
    if (!given.empty()) return fs::absolute(given);
    if (const char* e = std::getenv("GC_ROOT")) return fs::absolute(e);
    fs::path exe = fs::read_symlink("/proc/self/exe");   // <root>/cpp/build/gesture-live
    for (fs::path p = exe.parent_path(); !p.empty() && p != p.root_path(); p = p.parent_path())
        if (fs::exists(p / "config.toml") && fs::exists(p / "cpp")) return p;
    return fs::current_path();
}

void notify(bool enabled, const std::string& title, const std::string& body = "") {
    if (!enabled) return;
    spawn_detached({"notify-send", "-a", "Gesture Control", "-i", "camera-web", "-t", "2500", title, body});
}

int run_and_wait(const std::vector<std::string>& argv) {
    std::vector<char*> a;
    for (auto& s : argv) a.push_back(const_cast<char*>(s.c_str()));
    a.push_back(nullptr);
    pid_t pid;
    if (posix_spawn(&pid, a[0], nullptr, nullptr, a.data(), environ) != 0) return -1;
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

double cpu_seconds() {
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e6;
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    double pos = q / 100 * (v.size() - 1);   // numpy's default (linear) percentile
    size_t lo = static_cast<size_t>(pos);
    size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

std::string num_or_null(double v) {
    if (v < 0) return "null";
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}

// recent hand frames, so "oops" can save what led to the last action as "not a gesture"
struct Recent {
    struct F {
        double t;
        std::array<double, N_FEATURES> feat;
    };
    std::deque<F> frames;
    std::optional<std::pair<double, std::string>> last_action;
    void add(double t, const std::array<double, N_FEATURES>& f) {
        frames.push_back({t, f});
        while (!frames.empty() && t - frames.front().t > 4.0) frames.pop_front();
    }
};

bool append_none_samples(const fs::path& csv, const std::vector<Recent::F>& fr) {
    bool fresh = !fs::exists(csv);
    std::ofstream o(csv, std::ios::app);
    if (!o) return false;
    if (fresh) {
        o << "label,user,session,timestamp";
        for (int i = 0; i < N_FEATURES; ++i) o << ",f" << i;
        o << "\n";
    }
    std::string session = "oops-none-oops-" + std::to_string(std::time(nullptr)), ts = iso_now(false);
    char b[24];
    for (auto& f : fr) {
        o << "none,oops," << session << "," << ts;
        for (double v : f.feat) {
            std::snprintf(b, sizeof b, ",%.5f", v);
            o << b;
        }
        o << "\n";
    }
    return static_cast<bool>(o);
}

}  // namespace

int main(int argc, char** argv) {
    bool dry = false, force_rules = false, flip = false;
    std::string profile = "default", camera = "/dev/video0", root_arg;
    double seconds = 0;
    int threads = 2, check = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << a << " needs a value\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--dry-run") dry = true;
        else if (a == "--rules") force_rules = true;
        else if (a == "--flip-handedness") flip = true;
        else if (a == "--profile") profile = val();
        else if (a == "--camera") camera = val();
        else if (a == "--seconds") seconds = std::stod(val());
        else if (a == "--threads") threads = std::stoi(val());
        else if (a == "--root") root_arg = val();
        else if (a == "--check") check = std::stoi(val());
        else if (a == "--no-preview") {}   // accepted for compatibility: this program never has a window
        else if (a == "-h" || a == "--help") {
            std::cout << USAGE;
            return 0;
        } else {
            std::cerr << "unknown option " << a << "\n" << USAGE;
            return 2;
        }
    }
    if (camera.find('/') == std::string::npos) camera = "/dev/video" + camera;

    fs::path root = find_root(root_arg);
    fs::path logs = root / "logs";
    fs::create_directories(logs);
    std::signal(SIGINT, [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });
    std::signal(SIGUSR1, [](int) { g_oops = true; });

    Config cfg;
    std::unique_ptr<Classifier> clf;
    std::unique_ptr<Backend> backend;
    std::unique_ptr<Camera> cam;
    std::unique_ptr<HandTracker> tracker;
    try {
        cfg = load_config((root / "config.toml").string(), profile);
        clf = std::make_unique<Classifier>((root / "models" / "gesture_clf.gcm").string(), cfg.settings.min_confidence,
                                           cfg.settings.require_rules_agree, force_rules);
        if (dry) backend = std::make_unique<DryRun>(cfg.actions);
        else backend = std::make_unique<Uinput>(cfg.actions);
        for (const char* m : {"cpp/models/palm_detection_mediapipe_2023feb.onnx",
                              "cpp/models/handpose_estimation_mediapipe_2023feb.onnx"})
            if (!fs::exists(root / m))
                throw std::runtime_error(std::string("missing ") + m + ". Run: gesture-control download-models");
        tracker = std::make_unique<HandTracker>((root / "cpp/models/palm_detection_mediapipe_2023feb.onnx").string(),
                                                (root / "cpp/models/handpose_estimation_mediapipe_2023feb.onnx").string(),
                                                threads);
        tracker->flip_handedness = flip;
        cam = std::make_unique<Camera>(camera);
    } catch (const std::exception& e) {
        std::cerr << "gesture-live: " << e.what() << "\n";
        notify(cfg.settings.notify, "Gesture control couldn't start", e.what());
        return 1;
    }
    const Settings& st = cfg.settings;
    auto say = [&](const std::string& t, const std::string& b = "") { notify(st.notify, t, b); };

    // --check: save raw frames + our landmarks for tools/compare_tracker.py
    if (check > 0) {
        fs::path dir = logs / "check";
        fs::create_directories(dir);
        std::ofstream raw(dir / "frames.rgb", std::ios::binary), csv(dir / "cpp_landmarks.csv");
        csv << "frame,t,found,left,presence,detected";
        for (int i = 0; i < 63; ++i) csv << ",p" << i;
        csv << "\n";
        std::cout << "hold your hand in view and move it around; saving " << check << " frames..." << std::endl;
        Frame f;
        double t0 = now_s();
        for (int n = 0; n < check && !g_stop;) {
            if (!cam->read(f)) break;
            auto h = tracker->process(f);
            raw.write(reinterpret_cast<const char*>(f.rgb.data()), static_cast<std::streamsize>(f.rgb.size()));
            csv << n << "," << (f.t - t0) << "," << (h ? 1 : 0) << "," << (h && h->left) << "," << (h ? h->presence : 0)
                << "," << (h && h->detected);
            char b[32];
            for (int i = 0; i < 21; ++i)
                for (int c = 0; c < 3; ++c) {
                    std::snprintf(b, sizeof b, ",%.6f", h ? h->pts[i][c] : 0.0);
                    csv << b;
                }
            csv << "\n";
            ++n;
        }
        std::ofstream(dir / "info.txt") << "640 480 " << check << "\n";
        std::cout << "saved to " << dir << ". Now: python tools/compare_tracker.py" << std::endl;
        return 0;
    }

    std::ofstream(logs / "run.pid") << getpid() << "\n";
    char stamp[32];
    {
        time_t now = std::time(nullptr);
        tm lt;
        localtime_r(&now, &lt);
        strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &lt);
    }
    std::ofstream event_log(logs / (std::string("events-") + stamp + ".jsonl"));
    auto log = [&](const std::string& event, const std::string& extra) {
        event_log << "{\"time\": " << json_str(iso_now(true)) << ", \"event\": " << json_str(event) << extra << "}\n";
        event_log.flush();
    };

    Engine engine(st);
    Recent recent;
    int corrections = 0;
    auto handle_oops = [&](double now) {
        if (!recent.last_action || now - recent.last_action->first > 10.0) {
            say("Oops: nothing to correct", "No action in the last 10 seconds.");
            return;
        }
        auto [t_act, kind] = *recent.last_action;
        std::vector<Recent::F> fr;
        for (auto& f : recent.frames)
            if (f.t >= t_act - 1.5 && f.t <= t_act) fr.push_back(f);
        if (!fr.empty() && !append_none_samples(root / "data" / "samples.csv", fr)) {
            say("Oops couldn't be saved", "Can't write data/samples.csv");
            return;
        }
        corrections += static_cast<int>(fr.size());
        recent.last_action.reset();
        log("oops", ", \"corrected\": " + json_str(kind) + ", \"frames\": " + std::to_string(fr.size()));
        std::string nice = kind;
        std::replace(nice.begin(), nice.end(), '_', ' ');
        say("Got it: that " + nice + " was a mistake",
            "Saved " + std::to_string(fr.size()) + " frames as 'not a gesture'. It retrains when you quit.");
    };

    std::string custom;
    for (auto& c : clf->custom()) custom += (custom.empty() ? "" : ", ") + c;
    std::cout << "gesture-live running | model: " << clf->kind << " | profile: " << profile << " | "
              << (dry ? "dry run" : "live") << (custom.empty() ? "" : " | custom gestures: " + custom)
              << " | Ctrl+C to quit" << std::endl;
    say("Gesture control is on", "Hold a fist for 1 s to pause it.");

    // stats
    double t0 = now_s(), cpu0 = cpu_seconds(), last_hand_t = t0;
    long frames = 0, hand_frames = 0, idle_skipped = 0, detections = 0;
    std::vector<double> proc_ms, track_ms, latency_ms;
    std::map<std::string, long> counts;
    int skip = 0;
    Frame f;
    bool camera_failed = false;
    while (!g_stop && !(seconds > 0 && now_s() - t0 > seconds)) {
        while (waitpid(-1, nullptr, WNOHANG) > 0) {}   // reap finished notify-send / run: programs
        double t_peek = now_s();
        bool idle = t_peek - last_hand_t > st.idle_after_s;
        skip = idle ? (skip + 1) % std::max(st.idle_every, 1) : 0;
        // no hand tracked: search for a palm every 2nd frame (the search costs ~25 ms, tracking much less)
        bool searching = !tracker->tracking();
        bool process = !(idle && skip) && !(searching && !idle && (frames % 2));
        if (!cam->read(f, process)) {
            if (g_stop) break;
            camera_failed = true;
            break;
        }
        ++frames;
        if (g_oops.exchange(false)) handle_oops(f.t);
        if (!process) {
            ++idle_skipped;   // battery saver: frame dropped without converting or tracking it
            continue;
        }
        double s = now_s();
        auto hand = tracker->process(f);
        track_ms.push_back((now_s() - s) * 1000);
        std::vector<Event> events;
        std::string label;
        if (!hand) {
            events = engine.update(f.t, std::nullopt, nullptr);
        } else {
            last_hand_t = f.t;
            ++hand_frames;
            detections += hand->detected;
            auto feat = features(hand->pts, hand->left);
            label = clf->predict_features(feat, hand->pts).first;
            recent.add(f.t, feat);
            events = engine.update(f.t, label, &hand->pts);
        }
        for (auto& e : events) {
            backend->send(e);
            if (e.kind != "move") recent.last_action = {{e.t, e.kind}};
            ++counts[e.kind];
            double lat = (now_s() - e.t) * 1000;
            if (e.kind == "toggle")
                say(e.enabled ? "Gesture control on" : "Gesture control paused",
                    e.enabled ? "" : "Hold a fist for 1 s to turn it back on.");
            if (e.kind != "move") {
                latency_ms.push_back(lat);
                char b[64];
                std::snprintf(b, sizeof b, ", \"latency_ms\": %.1f", lat);
                log(e.kind, ", \"label\": " + (label.empty() ? std::string("null") : json_str(label)) + b);
            }
        }
        proc_ms.push_back((now_s() - f.t) * 1000);
    }

    cam.reset();
    backend.reset();
    std::error_code ec;
    fs::remove(logs / "run.pid", ec);
    double wall = now_s() - t0, non_move = 0;
    for (auto& [k, v] : counts)
        if (k != "move") non_move += v;
    std::ostringstream js;
    js << "{\n  \"program\": \"gesture-live (C++)\",\n  \"seconds\": " << num_or_null(wall) << ",\n  \"frames\": " << frames
       << ",\n  \"fps\": " << num_or_null(frames / wall) << ",\n  \"hand_in_view\": " << (frames ? 1.0 * hand_frames / frames : 0)
       << ",\n  \"battery_saver_share\": " << (frames ? 1.0 * idle_skipped / frames : 0)
       << ",\n  \"palm_detections\": " << detections
       << ",\n  \"tracker_ms_p50\": " << num_or_null(pct(track_ms, 50))
       << ",\n  \"processing_ms_p50\": " << num_or_null(pct(proc_ms, 50))
       << ",\n  \"processing_ms_p95\": " << num_or_null(pct(proc_ms, 95))
       << ",\n  \"action_latency_ms_p50\": " << num_or_null(pct(latency_ms, 50))
       << ",\n  \"action_latency_ms_p95\": " << num_or_null(pct(latency_ms, 95))
       << ",\n  \"cpu_percent_one_core\": " << num_or_null(100 * (cpu_seconds() - cpu0) / wall)
       << ",\n  \"max_memory_mb\": " << [] { rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_maxrss / 1024; }()
       << ",\n  \"events\": {";
    bool first = true;
    for (auto& [k, v] : counts) js << (first ? "" : ", ") << json_str(k) << ": " << v, first = false;
    js << "},\n  \"non_move_events_per_hour\": " << num_or_null(non_move / wall * 3600) << ",\n  \"model\": " << json_str(clf->kind)
       << ",\n  \"profile\": " << json_str(profile) << ",\n  \"dry_run\": " << (dry ? "true" : "false")
       << ",\n  \"oops_frames_saved\": " << corrections << "\n}\n";
    std::ofstream(logs / (std::string("session-") + stamp + ".json")) << js.str();
    std::cout << js.str();

    if (camera_failed) {
        std::cerr << "gesture-live: the camera stopped sending frames\n";
        say("Gesture control stopped", "The camera stopped sending frames.");
        return 1;
    }
    if (corrections) {
        fs::path py = root / ".venv" / "bin" / "python";
        if (!fs::exists(py)) {
            std::cout << corrections << " corrected frames saved; retrain with: gesture-control train\n";
        } else {
            std::cout << "retraining with " << corrections << " corrected frames..." << std::endl;
            fs::current_path(root);
            int rc = run_and_wait({py.string(), "-m", "gesture_control.train"});
            say(rc == 0 ? "Gesture control retrained" : "Retraining failed",
                rc == 0 ? "Learned from " + std::to_string(corrections) + " corrected frames." : "Run gesture-control train to see why.");
        }
    }
    return 0;
}
