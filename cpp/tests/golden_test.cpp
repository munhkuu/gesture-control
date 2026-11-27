// Checks the C++ port against the Python version on golden data written by
// `gesture-control export-cpp --golden` (make test runs it), plus a few direct unit checks.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "../src/actions.h"
#include "../src/classifier.h"
#include "../src/engine.h"
#include "../src/landmarks.h"
#include "../src/settings.h"

using namespace gc;

static int failures = 0;
#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++failures;                                               \
            if (failures <= 20) std::cerr << "FAIL: " << msg << "\n"; \
        }                                                             \
    } while (0)

static std::string root_dir() {
    const char* r = std::getenv("GC_ROOT");
    return r ? r : "..";
}

// One golden file per model: features-knn.txt + knn.gcm (synthetic), features-mlp.txt + mlp.gcm
// (synthetic), and optionally features-real.txt + models/gesture_clf.gcm (your own data, local only).
static void test_features(const std::string& golden_path, const std::string& model_path, bool required) {
    std::ifstream f(golden_path);
    if (!f) {
        if (required) CHECK(false, "missing " << golden_path << " (run gesture-control export-cpp --golden)");
        return;
    }
    std::string line;
    double min_conf = Settings{}.min_confidence;   // header: "# model knn min_confidence 1.0; ..."
    if (std::getline(f, line)) {
        auto at = line.find("min_confidence ");
        if (at != std::string::npos) min_conf = std::stod(line.substr(at + 15));
    }
    Classifier clf(model_path, min_conf, Settings{}.require_rules_agree);
    if (required) CHECK(clf.kind != "rules", "model " << model_path << " didn't load");
    int n = 0, rules_bad = 0, clf_bad = 0, meas_bad = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        std::string want_rules, want_label;
        double want_conf;
        in >> want_rules >> want_label >> want_conf;
        std::array<double, N_FEATURES> feat{};
        for (auto& v : feat) in >> v;
        double meas[15];
        for (auto& v : meas) in >> v;
        Pts p;
        for (int i = 0; i < 21; ++i)
            for (int c = 0; c < 3; ++c) p[i][c] = feat[i * 3 + c];
        auto mi = model_input(feat);
        for (int i = 0; i < 15; ++i)
            if (std::fabs(mi[N_FEATURES + i] - meas[i]) > 1e-9) ++meas_bad;
        if (rules::classify(p) != want_rules) ++rules_bad;
        auto [label, conf] = clf.predict_features(feat, p);
        if (label != want_label || std::fabs(conf - want_conf) > 1e-9) {
            if (++clf_bad <= 5)
                std::cerr << "  sample " << n << ": C++ " << label << " " << conf << ", Python " << want_label << " "
                          << want_conf << "\n";
        }
        ++n;
    }
    CHECK(n > 0, "no golden feature rows");
    CHECK(meas_bad == 0, meas_bad << " measurement values differ");
    CHECK(rules_bad == 0, rules_bad << "/" << n << " rules labels differ");
    CHECK(clf_bad == 0, clf_bad << "/" << n << " classifier answers differ (model " << clf.kind << ")");
    std::cout << "features: " << n << " samples (" << golden_path.substr(golden_path.rfind('/') + 1) << "), model " << clf.kind << ", rules diff " << rules_bad
              << ", classifier diff " << clf_bad << ", measurement diff " << meas_bad << "\n";
}

static void test_engine(const std::string& root) {
    std::ifstream f(root + "/cpp/tests/golden/engine.txt");
    if (!f) {
        CHECK(false, "missing golden/engine.txt");
        return;
    }
    std::string line;
    Engine e;
    std::vector<Event> got;
    size_t next = 0;   // index of the next expected event in `got`
    int frames = 0, events = 0, bad = 0, seed = -1;
    auto finish_frame = [&] {
        if (next != got.size() && ++bad <= 5)
            std::cerr << "  seed " << seed << " frame " << frames << ": C++ made " << got.size() - next
                      << " extra event(s), first " << got[next].kind << "\n";
    };
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        char tag;
        in >> tag;
        if (tag == 'S') {
            if (frames) finish_frame();
            int inv;
            Settings s;
            in >> seed >> inv >> s.move_start;
            s.scroll_invert = inv;
            e = Engine(s);
            got.clear();
            next = 0;
        } else if (tag == 'F') {
            if (frames) finish_frame();
            double t;
            std::string label;
            in >> t >> label;
            Pts p{};
            std::optional<std::string> lab;
            if (label != "-") {
                lab = label;
                for (auto& pt : p)
                    for (auto& v : pt) in >> v;
            }
            got = e.update(t, lab, lab ? &p : nullptr);
            next = 0;
            ++frames;
        } else if (tag == 'E') {
            std::string kind;
            double dx, dy;
            int ticks, en;
            in >> kind >> dx >> dy >> ticks >> en;
            ++events;
            if (next >= got.size()) {
                if (++bad <= 5)
                    std::cerr << "  seed " << seed << " frame " << frames << ": Python made " << kind << ", C++ nothing\n";
                continue;
            }
            const Event& g = got[next++];
            bool same = g.kind == kind && std::fabs(g.dx - dx) < 1e-6 && std::fabs(g.dy - dy) < 1e-6 &&
                        g.ticks == ticks && g.enabled == static_cast<bool>(en);
            if (!same && ++bad <= 5)
                std::cerr << "  seed " << seed << " frame " << frames << ": C++ " << g.kind << " " << g.dx << ","
                          << g.dy << " t" << g.ticks << " vs Python " << kind << " " << dx << "," << dy << " t"
                          << ticks << "\n";
        }
    }
    finish_frame();
    CHECK(frames > 0, "no golden engine frames");
    CHECK(bad == 0, bad << " engine mismatches over " << frames << " frames");
    std::cout << "engine: " << frames << " frames, " << events << " Python events, mismatches " << bad << "\n";
}

static void test_config() {
    Config c = parse_config(
        "[settings]\nhold_frames = 5   # comment\nscroll_invert = true\n\n"
        "[profiles.default]\nopen_palm = \"playpause\"\nthumbs_up = \"run: notify-send 'hi there'\"\n"
        "[profiles.slides]          # run with --profile slides\nopen_palm = \"b\"\n",
        "slides");
    CHECK(c.settings.hold_frames == 5, "hold_frames");
    CHECK(c.settings.scroll_invert, "scroll_invert");
    CHECK(c.actions["open_palm"] == "b", "profile override");
    CHECK(c.actions["thumbs_up"] == "run: notify-send 'hi there'", "default kept under profile");
    bool threw = false;
    try {
        parse_config("[settings]\nnot_a_setting = 1\n");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "unknown setting must be an error");
    threw = false;
    try {
        parse_config("[profiles.default]\n", "nope");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "unknown profile must be an error");
}

static void test_actions(const std::string& root) {
    auto cmd = parse_command("run: notify-send \"hi there\" 'a b' c");
    CHECK(cmd && cmd->size() == 4 && (*cmd)[1] == "hi there" && (*cmd)[2] == "a b", "run: splitting");
    CHECK(!parse_command("ctrl+alt+t"), "key combo is not a command");
    CHECK(parse_combo("alt+shift+tab").size() == 3, "combo length");
    bool threw = false;
    try {
        parse_combo("ctrl+notakey");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "unknown key must be an error");
    // every action in the real config.toml must parse, in every profile
    for (const char* prof : {"default", "slides", "music"}) {
        try {
            Config c = load_config(root + "/config.toml", prof);
            DryRun d(c.actions);
        } catch (const std::exception& ex) {
            CHECK(false, "config.toml profile " << prof << ": " << ex.what());
        }
    }
}

int main() {
    std::string root = root_dir();
    test_config();
    test_actions(root);
    const std::string g = root + "/cpp/tests/golden/";
    test_features(g + "features-knn.txt", g + "knn.gcm", true);
    test_features(g + "features-mlp.txt", g + "mlp.gcm", true);
    test_features(g + "features-real.txt", root + "/models/gesture_clf.gcm", false);
    test_engine(root);
    if (failures) {
        std::cout << failures << " check(s) FAILED\n";
        return 1;
    }
    std::cout << "all checks passed\n";
    return 0;
}
