// Observation.h — структура наблюдения x_t и базовые типы (Sample/Sequence).

#pragma once

#include <array>
#include <string>
#include <vector>

// Observation — одно наблюдение x_t = (v, dt, duration, angle).
struct Observation final {
    double v = 0.0;
    double dt = 0.0;
    double duration = 0.0;
    double angle = 0.0;

    static constexpr int kDim = 4;

    std::array<double, kDim> asVector() const noexcept {
        // Удобно для HMM: доступ к координатам x[d].
        return {v, dt, duration, angle};
    }

    std::string toString() const;
};

// Алиасы: Sample и Sequence.
using Sample = Observation;
using Sequence = std::vector<Sample>;

