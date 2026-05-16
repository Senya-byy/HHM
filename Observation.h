// Observation.h — структура наблюдения x_t и базовые типы (Sample/Sequence).

#pragma once

#include <array>
#include <vector>

// Observation — одно наблюдение x_t = (v, dt, duration, angle).
struct Observation final {
    double v = 0.0;
    double dt = 0.0;
    double duration = 0.0;
    double angle = 0.0;

    static constexpr int kDim = 4;

    std::array<double, kDim> asVector() const noexcept {
        return {v, dt, duration, angle};
    }
};

using Sequence = std::vector<Observation>;
