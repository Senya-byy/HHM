#pragma once

#include <array>
#include <vector>

#include "Observation.h"

// Quantizer — квантование x_t в символ (M=81) по p10/p90 train Анны.
class Quantizer final {
public:
    static constexpr int kBins = 3;
    static constexpr int kAlphabet = 81;

    // Обучение: считаем p10/p90 по train Анны.
    void fit(const std::vector<Sequence>& trainLegit);

    // Квантование одного наблюдения в символ [0..80].
    int encode(const Sample& s) const;

    // Квантование всей последовательности (нужно для цепей Маркова).
    std::vector<int> encodeSequence(const Sequence& seq) const;

    // Пороги для отчёта.
    const std::array<double, 4>& p10() const noexcept { return p10_; }
    const std::array<double, 4>& p90() const noexcept { return p90_; }

private:
    // Границы: p10 и p90, уровни: 0/1/2.
    std::array<double, 4> p10_{};
    std::array<double, 4> p90_{};

    static double percentile(std::vector<double> values, double q); // q in [0,1]
    static int bin3(double x, double p10, double p90);
};

