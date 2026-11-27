#include "classifier.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace gc {

namespace {
struct Reader {
    std::ifstream f;
    std::string path;
    uint32_t u32() {
        uint32_t v;
        read(&v, 4);
        return v;
    }
    void f64(std::vector<double>& out, size_t n) {
        out.resize(n);
        read(out.data(), n * 8);
    }
    void read(void* p, size_t n) {
        if (!f.read(static_cast<char*>(p), static_cast<std::streamsize>(n)))
            throw std::runtime_error(path + " is cut short; re-export it: gesture-control export-cpp");
    }
};
}  // namespace

Classifier::Classifier(const std::string& path, double min_confidence, bool require_rules_agree, bool force_rules)
    : min_conf_(min_confidence), agree_(require_rules_agree) {
    if (force_rules) return;
    Reader r{std::ifstream(path, std::ios::binary), path};
    if (!r.f) return;   // no trained model: rules
    char magic[4];
    r.read(magic, 4);
    if (std::memcmp(magic, "GCM1", 4) != 0) throw std::runtime_error(path + " is not a gesture model file");
    type_ = static_cast<int>(r.u32());
    uint32_t nc = r.u32();
    for (uint32_t i = 0; i < nc; ++i) {
        std::string s(r.u32(), '\0');
        r.read(s.data(), s.size());
        classes.push_back(s);
    }
    uint32_t nf = r.u32();
    if (nf != N_MODEL_INPUT) throw std::runtime_error(path + ": model expects " + std::to_string(nf) + " inputs, not 78");
    r.f64(mean_, nf);
    r.f64(scale_, nf);
    if (type_ == 1) {
        k_ = static_cast<int>(r.u32());
        n_ = static_cast<int>(r.u32());
        r.f64(X_, static_cast<size_t>(n_) * nf);
        y_.resize(n_);
        r.read(y_.data(), y_.size() * 4);
        kind = "knn";
    } else if (type_ == 2) {
        uint32_t nl = r.u32();
        for (uint32_t i = 0; i < nl; ++i) {
            Layer L;
            L.rows = static_cast<int>(r.u32());
            L.cols = static_cast<int>(r.u32());
            r.f64(L.W, static_cast<size_t>(L.rows) * L.cols);
            r.f64(L.b, L.cols);
            layers_.push_back(std::move(L));
        }
        kind = "mlp";
    } else {
        throw std::runtime_error(path + ": unknown model type");
    }
}

std::vector<std::string> Classifier::custom() const {
    std::vector<std::string> out;
    for (auto& c : classes)
        if (!is_builtin(c)) out.push_back(c);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<double> Classifier::proba(const std::array<double, N_MODEL_INPUT>& raw) const {
    std::vector<double> x(N_MODEL_INPUT);
    for (int i = 0; i < N_MODEL_INPUT; ++i) x[i] = (raw[i] - mean_[i]) / scale_[i];
    std::vector<double> out(classes.size(), 0.0);
    if (type_ == 1) {
        // k nearest by Euclidean distance, uniform vote (sklearn KNeighborsClassifier default)
        std::vector<std::pair<double, int>> d(n_);
        for (int i = 0; i < n_; ++i) {
            const double* row = &X_[static_cast<size_t>(i) * N_MODEL_INPUT];
            double s = 0;
            for (int j = 0; j < N_MODEL_INPUT; ++j) {
                double v = x[j] - row[j];
                s += v * v;
            }
            d[i] = {s, i};
        }
        int k = std::min(k_, n_);
        std::partial_sort(d.begin(), d.begin() + k, d.end());
        for (int i = 0; i < k; ++i) out[y_[d[i].second]] += 1.0;
        for (auto& v : out) v /= k;
    } else {
        std::vector<double> a = x;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            std::vector<double> z(L.b);
            for (int r = 0; r < L.rows; ++r)
                for (int c = 0; c < L.cols; ++c) z[c] += a[r] * L.W[static_cast<size_t>(r) * L.cols + c];
            if (l + 1 < layers_.size())
                for (auto& v : z) v = std::max(v, 0.0);
            a = std::move(z);
        }
        double m = *std::max_element(a.begin(), a.end()), sum = 0;
        for (auto& v : a) sum += (v = std::exp(v - m));
        for (size_t i = 0; i < a.size(); ++i) out[i] = a[i] / sum;
    }
    return out;
}

std::pair<std::string, double> Classifier::predict_features(const std::array<double, N_FEATURES>& feat,
                                                            const Pts& p) const {
    if (type_ == 0) return {rules::classify(p), 1.0};
    auto pr = proba(model_input(feat));
    size_t i = static_cast<size_t>(std::max_element(pr.begin(), pr.end()) - pr.begin());   // first max, like argmax
    const std::string& label = classes[i];
    double conf = pr[i];
    if (conf < min_conf_) return {"none", conf};
    if (!is_builtin(label)) return {label, conf};   // custom gesture: the rules can't know it
    // act only when the model and the rules agree (relaxed hand triggering: 58% -> 0.2% of frames)
    if (agree_ && label != "none" && rules::classify(p) != label) return {"none", conf};
    return {label, conf};
}

std::pair<std::string, double> Classifier::predict(const Pts& p, bool left_hand) const {
    return predict_features(features(p, left_hand), p);
}

}  // namespace gc
