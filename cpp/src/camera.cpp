#include "camera.h"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace gc {

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do r = ioctl(fd, req, arg);
    while (r == -1 && errno == EINTR);
    return r;
}

Camera::Camera(const std::string& device, int w, int h) : w_(w), h_(h) {
    fd_ = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("can't open " + device + ": " + std::strerror(errno));
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = static_cast<__u32>(w);
    fmt.fmt.pix.height = static_cast<__u32>(h);
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0)
        throw std::runtime_error("camera doesn't accept 640x480 YUYV: " + std::string(std::strerror(errno)) +
                                 ". Is another app using it?");
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV || fmt.fmt.pix.width != static_cast<__u32>(w) ||
        fmt.fmt.pix.height != static_cast<__u32>(h))
        throw std::runtime_error("camera gave a different format than 640x480 YUYV");
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe = {1, 30};
    xioctl(fd_, VIDIOC_S_PARM, &parm);   // best effort

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) throw std::runtime_error("camera: no capture buffers");
    for (unsigned i = 0; i < req.count; ++i) {
        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &b) < 0) throw std::runtime_error("camera: QUERYBUF failed");
        void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
        if (p == MAP_FAILED) throw std::runtime_error("camera: mmap failed");
        bufs_.push_back({p, b.length});
        if (xioctl(fd_, VIDIOC_QBUF, &b) < 0) throw std::runtime_error("camera: QBUF failed");
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0)
        throw std::runtime_error("camera won't start: " + std::string(std::strerror(errno)) + ". Is another app using it?");
}

Camera::~Camera() {
    if (fd_ < 0) return;
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_STREAMOFF, &type);
    for (auto& b : bufs_) munmap(b.p, b.len);
    close(fd_);
}

static inline uint8_t clamp8(int v) { return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v); }

bool Camera::read(Frame& out, bool convert) {
    pollfd pfd{fd_, POLLIN, 0};
    int r;
    do r = poll(&pfd, 1, 2000);
    while (r < 0 && errno == EINTR);
    if (r <= 0) return false;   // 2 s with no frame: the camera stopped
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &b) < 0) return errno == EAGAIN ? read(out, convert) : false;
    out.t = now_s();
    out.w = w_;
    out.h = h_;
    if (convert) {
        out.rgb.resize(static_cast<size_t>(w_) * h_ * 3);
        const uint8_t* src = static_cast<const uint8_t*>(bufs_[b.index].p);
        // YUYV (BT.601 limited range, what webcams send) -> RGB, mirrored horizontally
        for (int y = 0; y < h_; ++y) {
            const uint8_t* row = src + static_cast<size_t>(y) * w_ * 2;
            uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * w_ * 3;
            for (int x = 0; x < w_; x += 2) {
                int y0 = row[x * 2] - 16, u = row[x * 2 + 1] - 128, y1 = row[x * 2 + 2] - 16, v = row[x * 2 + 3] - 128;
                int rv = 409 * v, gu = -100 * u - 208 * v, bu = 516 * u;
                int c0 = 298 * y0, c1 = 298 * y1;
                uint8_t* p0 = dst + (w_ - 1 - x) * 3;   // mirrored positions
                uint8_t* p1 = dst + (w_ - 2 - x) * 3;
                p0[0] = clamp8((c0 + rv + 128) >> 8), p0[1] = clamp8((c0 + gu + 128) >> 8), p0[2] = clamp8((c0 + bu + 128) >> 8);
                p1[0] = clamp8((c1 + rv + 128) >> 8), p1[1] = clamp8((c1 + gu + 128) >> 8), p1[2] = clamp8((c1 + bu + 128) >> 8);
            }
        }
    }
    xioctl(fd_, VIDIOC_QBUF, &b);
    return true;
}

}  // namespace gc
