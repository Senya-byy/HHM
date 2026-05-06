#pragma once

#include <vector>

// Metrics — FAR/FRR/EER по score=logP и порогу τ.
struct ScoreStats final {
    double mean = 0.0;
    double stddev = 0.0;
};

struct EerResult final {
    double threshold = 0.0;
    double far = 0.0;
    double frr = 0.0;
    double eer = 0.0; // approx (far+frr)/2 at chosen threshold

    ScoreStats genuine;
    ScoreStats impostor;
};

class Metrics final {
public:
    // mean/std для отчёта.
    static ScoreStats meanStddev(const std::vector<double>& v);

    // FAR: доля чужих, принятых по порогу.
    static double farAt(const std::vector<double>& impostor, double threshold);

    // FRR: доля своих, отклонённых по порогу.
    static double frrAt(const std::vector<double>& genuine, double threshold);

    // Поиск EER перебором порогов (шаг задаётся в config.h).
    static EerResult findEer(const std::vector<double>& genuine,
                             const std::vector<double>& impostor,
                             double step);
};

