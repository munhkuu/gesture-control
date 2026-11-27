// Hand tracking with MediaPipe's two models through ONNX Runtime, the way MediaPipe's own
// hand landmarker works:
//   1. palm detector (192x192) finds a palm when no hand is being tracked
//   2. the palm box is rotated upright, enlarged and cropped to 224x224
//   3. the landmark model gives 21 points + "is this a hand" + left/right
//   4. next frame's crop comes from these landmarks, so step 1 is skipped while tracking
#pragma once

#include <onnxruntime_cxx_api.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "camera.h"
#include "landmarks.h"

namespace gc {

struct Hand {
    Pts pts;                  // x, y in 0..1 of the frame; z like MediaPipe (scaled by frame width)
    bool left = false;
    double presence = 0;      // landmark model's "this is a hand" score
    bool detected = false;    // true if the palm detector ran this frame
};

struct RotRect {
    double cx, cy, w, h, rot;   // pixels, radians
};

class HandTracker {
public:
    HandTracker(const std::string& palm_model, const std::string& hand_model, int threads = 2);
    std::optional<Hand> process(const Frame& f);
    void reset() { roi_.reset(); }
    bool tracking() const { return roi_.has_value(); }

    double min_detection = 0.5, min_presence = 0.5;
    bool flip_handedness = false;   // set if left/right comes out reversed vs MediaPipe

private:
    std::optional<RotRect> detect_palm(const Frame& f);
    std::optional<Hand> landmarks(const Frame& f, const RotRect& r);

    Ort::Env env_;
    Ort::SessionOptions opts_;
    std::unique_ptr<Ort::Session> palm_, hand_;
    Ort::MemoryInfo mem_;
    std::vector<std::pair<float, float>> anchors_;
    std::vector<float> palm_in_, hand_in_;
    std::optional<RotRect> roi_;
};

// exposed for tests
RotRect rect_from_landmarks(const Pts& px);   // px: pixel coordinates
void warp_crop(const Frame& f, const RotRect& r, int size, std::vector<float>& out);

}  // namespace gc
