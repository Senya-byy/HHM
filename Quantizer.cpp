#include "Quantizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Quantizer.cpp — реализация квантования (p10/p90 и кодирование в M=81).

double Quantizer::percentile(std::vector<double> values, double q) {
    // Перцентиль q∈[0,1] по отсортированным значениям (линейная интерполяция).
    if (values.empty()) {// если пустой вектор, то выбрасываем исключение
        throw std::invalid_argument("Quantizer::percentile: empty values");
    }
    if (q <= 0.0) {// если q <= 0, то возвращаем минимальное значение
        return *std::min_element(values.begin(), values.end());
    }
    if (q >= 1.0) {
        return *std::max_element(values.begin(), values.end());
    }
    std::sort(values.begin(), values.end()); // сортируем вектор
    // Индекс в отсортированном массиве (линейная интерполяция).
    // находим индекс для данного процентиля
    const double idx = q * static_cast<double>(values.size() - 1); // 
    const std::size_t i0 = static_cast<std::size_t>(idx); // берем целую часть индекса
    std::size_t i1 = i0 + 1; // берем следующий индекс
    if (i1 >= values.size()) i1 = values.size() - 1; // если следующий индекс больше размера вектора, то берем последний индекс
    const double w = idx - static_cast<double>(i0); // находим дробную часть индекса
    return values[i0] * (1.0 - w) + values[i1] * w; // возвращаем значение наиближайщее к процентилю
}

int Quantizer::bin3(double x, double p10, double p90) {
    // 3 уровня: 0 (ниже p10), 1 (между), 2 (выше p90).
    if (x < p10) return 0;
    if (x > p90) return 2;
    return 1;
}

void Quantizer::fit(const std::vector<Sequence>& trainLegit) {
    // границы квантования считаются только по train Анны.
    std::vector<double> v, dt, dur, ang;
    for (const auto& seq : trainLegit) { // проходим по всем последовательностям
        for (const auto& s : seq) { // проходим по всем наблюдениям в последовательности
            v.push_back(s.v); // добавляем скорость в вектор
            dt.push_back(s.dt); // добавляем время в вектор
            dur.push_back(s.duration); // добавляем длительность в вектор
            ang.push_back(s.angle); // добавляем угол в вектор
        }
    }
    if (v.empty()) { // если вектор пустой, то выбрасываем исключение
        throw std::invalid_argument("Quantizer::fit: empty training data");
    }

    p10_[0] = percentile(v, 0.10); // находим 10-й процентиль для скорости
    p90_[0] = percentile(v, 0.90); // находим 90-й процентиль для скорости  
    p10_[1] = percentile(dt, 0.10); // находим 10-й процентиль для времени
    p90_[1] = percentile(dt, 0.90); // находим 90-й процентиль для времени
    p10_[2] = percentile(dur, 0.10); // находим 10-й процентиль для длительности
    p90_[2] = percentile(dur, 0.90); // находим 90-й процентиль для длительности
    p10_[3] = percentile(ang, 0.10); // находим 10-й процентиль для угла
    p90_[3] = percentile(ang, 0.90); // находим 90-й процентиль для угла

    for (int d = 0; d < 4; ++d) { // проходим по всем признакам
        if (!(p10_[d] <= p90_[d])) { // если 10-й процентиль больше 90-го, то устанавливаем среднее значение между ними
            const double mid = 0.5 * (p10_[d] + p90_[d]); // находим среднее значение между 10-м и 90-м процентилями
            p10_[d] = mid - 1e-9; // устанавливаем 10-й процентиль на среднее значение минус 1e-9
            p90_[d] = mid + 1e-9; // устанавливаем 90-й процентиль на среднее значение плюс 1e-9
        }
    }
}

int Quantizer::encode(const Sample& s) const { // квантование одного наблюдения в символ [0..80]
    const int bV = bin3(s.v, p10_[0], p90_[0]); // квантование скорости
    const int bDt = bin3(s.dt, p10_[1], p90_[1]); // квантование времени
    const int bDur = bin3(s.duration, p10_[2], p90_[2]); // квантование длительности
    const int bAng = bin3(s.angle, p10_[3], p90_[3]); // квантование угла

    // кодирование в код [0..80] (основание 3).
    const int code = ((bV * 3 + bDt) * 3 + bDur) * 3 + bAng;
    return code;
}

std::vector<int> Quantizer::encodeSequence(const Sequence& seq) const { // квантование всей последовательности (нужно для цепей Маркова)
    std::vector<int> out; // вектор для хранения квантованных символов
    out.reserve(seq.size()); // резервируем память для вектора
    for (const auto& s : seq) out.push_back(encode(s)); // квантуем каждое наблюдение и добавляем в вектор
    return out; // возвращаем вектор квантованных символов
}

