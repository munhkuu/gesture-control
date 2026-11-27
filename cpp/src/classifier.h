// Gesture classifier: the exported kNN/MLP (models/gesture_clf.gcm) + the rules safety check.
// Port of gesture_control/classifier.py.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "landmarks.h"

namespace gc {

class Classifier {
public:
    // path missing or force_rules -> the hand-written rules
    Classifier(const std::string& path, double min_confidence, bool require_rules_agree, bool force_rules = false);
    std::pair<std::string, double> predict(const Pts& p, bool left_hand) const;
    std::pair<std::string, double> predict_features(const std::array<double, N_FEATURES>& feat, const Pts& p) const;

    std::string kind = "rules";
    std::vector<std::string> classes;
    std::vector<std::string> custom() const;

private:
    std::vector<double> proba(const std::array<double, N_MODEL_INPUT>& x) const;
    double min_conf_;
    bool agree_;
    int type_ = 0;   // 0 rules, 1 knn, 2 mlp
    std::vector<double> mean_, scale_;
    // knn
    int k_ = 5, n_ = 0;
    std::vector<double> X_;
    std::vector<unsigned> y_;
    // mlp
    struct Layer {
        int rows, cols;
        std::vector<double> W, b;
    };
    std::vector<Layer> layers_;
};

}  // namespace gc
