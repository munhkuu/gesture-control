#include "actions.h"

#include <fcntl.h>
#include <linux/uinput.h>
#include <spawn.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <thread>

extern char** environ;

namespace gc {

namespace {
struct KeyName {
    const char* name;
    int code;
};
// generated from <linux/input-event-codes.h> by the Makefile: {"KEY_A", 30}, ...
const KeyName KEY_TABLE[] = {
#include "keycodes.inc"
};

const std::map<std::string, std::string>& aliases() {
    static const std::map<std::string, std::string> a = {
        {"ctrl", "KEY_LEFTCTRL"}, {"alt", "KEY_LEFTALT"}, {"shift", "KEY_LEFTSHIFT"}, {"super", "KEY_LEFTMETA"},
        {"esc", "KEY_ESC"}, {"enter", "KEY_ENTER"}, {"playpause", "KEY_PLAYPAUSE"}, {"nextsong", "KEY_NEXTSONG"},
        {"previoussong", "KEY_PREVIOUSSONG"}};
    return a;
}

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
}  // namespace

std::optional<std::vector<std::string>> parse_command(const std::string& action) {
    std::string a = trim(action);
    std::string head = a.substr(0, 4);
    std::transform(head.begin(), head.end(), head.begin(), ::tolower);
    if (head != "run:") return std::nullopt;
    // shell-like word splitting with '...' and "..." quotes, nothing else interpreted
    std::vector<std::string> out;
    std::string cur;
    bool have = false;
    char quote = 0;
    for (size_t i = 4; i < a.size(); ++i) {
        char c = a[i];
        if (quote) {
            if (c == quote) quote = 0;
            else cur += c;
        } else if (c == '\'' || c == '"') {
            quote = c;
            have = true;
        } else if (c == ' ' || c == '\t') {
            if (have) out.push_back(cur), cur.clear(), have = false;
        } else {
            cur += c;
            have = true;
        }
    }
    if (quote) throw std::runtime_error("'" + action + "': unclosed quote");
    if (have) out.push_back(cur);
    if (out.empty()) throw std::runtime_error("'" + action + "': nothing to run after 'run:'");
    return out;
}

std::vector<int> parse_combo(const std::string& combo) {
    std::vector<int> out;
    std::string s = combo;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    size_t start = 0;
    while (true) {
        size_t plus = s.find('+', start);
        std::string part = trim(s.substr(start, plus == std::string::npos ? std::string::npos : plus - start));
        std::string name;
        auto al = aliases().find(part);
        if (al != aliases().end()) {
            name = al->second;
        } else {
            name = "KEY_" + part;
            std::transform(name.begin(), name.end(), name.begin(), ::toupper);
        }
        int code = -1;
        for (const auto& k : KEY_TABLE)
            if (name == k.name) code = k.code;
        if (part.empty() || code < 0) throw std::runtime_error("unknown key '" + part + "' in '" + combo + "'");
        out.push_back(code);
        if (plus == std::string::npos) break;
        start = plus + 1;
    }
    return out;
}

bool spawn_detached(const std::vector<std::string>& argv) {
    std::vector<char*> args;
    for (auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSID);
    pid_t pid;
    int rc = posix_spawnp(&pid, args[0], &fa, &attr, args.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attr);
    return rc == 0;   // the main loop reaps finished children
}

Backend::Backend(const std::map<std::string, std::string>& actions) {
    for (auto& [event, action] : actions) {
        names_[event] = action;
        if (auto cmd = parse_command(action)) commands_[event] = *cmd;
        else keys_[event] = parse_combo(action);
    }
}

void DryRun::send(const Event& e) {
    if (e.kind == "move") return;   // too many to print
    std::string what;
    if (e.kind == "scroll") what = "scroll " + std::string(e.ticks > 0 ? "+" : "") + std::to_string(e.ticks);
    else if (e.kind == "toggle") what = std::string("gesture control ") + (e.enabled ? "ON" : "OFF");
    else if (e.kind == "click") what = "click";
    else if (commands_.count(e.kind)) what = e.kind + " -> " + names_[e.kind];
    else what = e.kind + " -> " + (names_.count(e.kind) ? names_[e.kind] : "(nothing)");
    std::printf("[dry-run] %s\n", what.c_str());
    std::fflush(stdout);
}

Uinput::Uinput(const std::map<std::string, std::string>& actions) : Backend(actions) {
    fd_ = open("/dev/uinput", O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0)
        throw std::runtime_error(std::string("no write access to /dev/uinput (") + std::strerror(errno) +
                                 "). Run the udev setup in the README, or start with --dry-run");
    std::set<int> keys = {BTN_LEFT, BTN_RIGHT};
    for (auto& [_, combo] : keys_) keys.insert(combo.begin(), combo.end());
    ioctl(fd_, UI_SET_EVBIT, EV_KEY);
    for (int k : keys) ioctl(fd_, UI_SET_KEYBIT, k);
    ioctl(fd_, UI_SET_EVBIT, EV_REL);
    for (int r : {REL_X, REL_Y, REL_WHEEL}) ioctl(fd_, UI_SET_RELBIT, r);
    uinput_setup setup{};
    setup.id.bustype = BUS_VIRTUAL;
    setup.id.vendor = 0x1209;
    setup.id.product = 0x6763;
    std::snprintf(setup.name, sizeof setup.name, "gesture-control");
    if (ioctl(fd_, UI_DEV_SETUP, &setup) < 0 || ioctl(fd_, UI_DEV_CREATE) < 0) {
        close(fd_);
        throw std::runtime_error(std::string("couldn't create the virtual input device: ") + std::strerror(errno));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));   // let the desktop pick it up
}

Uinput::~Uinput() {
    if (fd_ >= 0) {
        ioctl(fd_, UI_DEV_DESTROY);
        close(fd_);
    }
}

void Uinput::emit(int type, int code, int value) {
    input_event ev{};
    ev.type = static_cast<__u16>(type);
    ev.code = static_cast<__u16>(code);
    ev.value = value;
    if (write(fd_, &ev, sizeof ev) < 0) { /* desktop busy: drop the event rather than block */ }
}

void Uinput::send(const Event& e) {
    if (e.kind == "move") {
        double fx = frac_x_ + e.dx, fy = frac_y_ + e.dy;
        int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
        frac_x_ = fx - ix;
        frac_y_ = fy - iy;
        if (ix) emit(EV_REL, REL_X, ix);
        if (iy) emit(EV_REL, REL_Y, iy);
    } else if (e.kind == "click") {
        emit(EV_KEY, BTN_LEFT, 1);
        emit(EV_SYN, SYN_REPORT, 0);
        emit(EV_KEY, BTN_LEFT, 0);
    } else if (e.kind == "scroll") {
        emit(EV_REL, REL_WHEEL, e.ticks);
    } else if (commands_.count(e.kind)) {
        spawn_detached(commands_[e.kind]);
        return;
    } else if (keys_.count(e.kind)) {
        const auto& combo = keys_[e.kind];
        for (int k : combo) emit(EV_KEY, k, 1);
        emit(EV_SYN, SYN_REPORT, 0);
        for (auto it = combo.rbegin(); it != combo.rend(); ++it) emit(EV_KEY, *it, 0);
    } else {
        return;
    }
    emit(EV_SYN, SYN_REPORT, 0);
}

}  // namespace gc
