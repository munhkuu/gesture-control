// Webcam through V4L2 directly (no OpenCV): 640x480 YUYV at 30 fps, converted to mirrored RGB.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gc {

struct Frame {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   // w*h*3, mirrored so moving right moves right
    double t = 0;               // seconds, steady clock, when the frame arrived
};

class Camera {
public:
    explicit Camera(const std::string& device = "/dev/video0", int w = 640, int h = 480);
    ~Camera();
    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;
    // Waits for the next frame. convert=false skips the YUYV->RGB work (battery saver frames).
    bool read(Frame& out, bool convert = true);

private:
    int fd_ = -1, w_, h_;
    struct Buf {
        void* p;
        size_t len;
    };
    std::vector<Buf> bufs_;
};

double now_s();

}  // namespace gc
