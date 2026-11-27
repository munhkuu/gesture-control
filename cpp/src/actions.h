// Sending events to the desktop: a virtual mouse + keyboard through /dev/uinput (works on
// Wayland), or a dry run that prints. Port of gesture_control/actions.py.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "engine.h"

namespace gc {

// "run: prog 'arg one' two" -> {"prog", "arg one", "two"}; nullopt for a key combo. No shell involved.
std::optional<std::vector<std::string>> parse_command(const std::string& action);
// "alt+shift+tab" -> key codes; throws on an unknown key name
std::vector<int> parse_combo(const std::string& combo);
// start a program detached (own session, no stdin/stdout); returns false if it couldn't start
bool spawn_detached(const std::vector<std::string>& argv);

class Backend {
public:
    explicit Backend(const std::map<std::string, std::string>& actions);
    virtual ~Backend() = default;
    virtual void send(const Event& e) = 0;

protected:
    std::map<std::string, std::vector<std::string>> commands_;
    std::map<std::string, std::vector<int>> keys_;
    std::map<std::string, std::string> names_;   // event -> original action text, for printing
};

class DryRun : public Backend {
public:
    using Backend::Backend;
    void send(const Event& e) override;
};

class Uinput : public Backend {
public:
    explicit Uinput(const std::map<std::string, std::string>& actions);   // throws if /dev/uinput isn't writable
    ~Uinput() override;
    void send(const Event& e) override;

private:
    void emit(int type, int code, int value);
    int fd_ = -1;
    double frac_x_ = 0, frac_y_ = 0;
};

}  // namespace gc
