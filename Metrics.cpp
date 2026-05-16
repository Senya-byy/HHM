#include "Metrics.h"

#include <cmath>

namespace {

double farAt(const std::vector<double>& impostor, double threshold) {
    if (impostor.empty()) return 0.0;
    int fa = 0;
    for (double s : impostor) {
        // Чужой принят по порогу.
        if (s >= threshold) ++fa;
    }
    return static_cast<double>(fa) / static_cast<double>(impostor.size());
}

double frrAt(const std::vector<double>& genuine, double threshold) {
    if (genuine.empty()) return 0.0;
    int fr = 0;
    for (double s : genuine) {
        // Свой отклонён по порогу.
        if (s < threshold) ++fr;
    }
    return static_cast<double>(fr) / static_cast<double>(genuine.size());
}

} // namespace

// Metrics.cpp — реализация FAR/FRR/EER.
ScoreStats Metrics::meanStddev(const std::vector<double>& v) {
    ScoreStats st;
    if (v.empty()) return st;
    double sum = 0.0;
    for (double x : v) sum += x;
    st.mean = sum / static_cast<double>(v.size());
    if (v.size() < 2) return st;
    double s2 = 0.0;
    for (double x : v) {
        const double d = x - st.mean;
        s2 += d * d;
    }
    st.stddev = std::sqrt(s2 / static_cast<double>(v.size() - 1));
    return st;
}

EerResult Metrics::findEer(const std::vector<double>& genuine,
                           const std::vector<double>& impostor,
                           double step) {
    EerResult r;
    r.genuine = meanStddev(genuine);
    r.impostor = meanStddev(impostor);

    if (genuine.empty() || impostor.empty()) return r;

    // Диапазон порогов: от минимума до максимума среди всех score.
    double lo = genuine[0];
    double hi = genuine[0];
    for (double x : genuine) { if (x < lo) lo = x; if (x > hi) hi = x; }
    for (double x : impostor) { if (x < lo) lo = x; if (x > hi) hi = x; }

    const double scanStep = (step > 0.0) ? step : 0.01;

    double bestThr = lo;
    double bestFar = 1.0;
    double bestFrr = 1.0;
    double bestDiff = 1e300;

    // Перебор порогов: ищем минимум |FAR - FRR|.
    for (double thr = lo; thr <= hi; thr += scanStep) {
        const double far = farAt(impostor, thr);
        const double frr = frrAt(genuine, thr);
        const double diff = std::fabs(far - frr);
        if (diff < bestDiff) {
            bestDiff = diff;
            bestThr = thr;
            bestFar = far;
            bestFrr = frr;
        }
    }

    r.threshold = bestThr;
    r.far = bestFar;
    r.frr = bestFrr;
    r.eer = 0.5 * (bestFar + bestFrr);
    return r;
}
