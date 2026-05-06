#include "MarkovChain1.h"

#include <cmath>
#include <stdexcept>

MarkovChain1::MarkovChain1(int alphabetSize)
    : M_(alphabetSize) {
    if (M_ <= 1) {
        throw std::invalid_argument("MarkovChain1: alphabetSize must be > 1");
    }
    pi_.assign(M_, 1.0 / static_cast<double>(M_)); // предполагаем равномерное распределение
    A_.assign(M_, std::vector<double>(M_, 1.0 / static_cast<double>(M_))); // предполагаем равномерное распределение
}

double MarkovChain1::safeLog(double p, double eps) { // логарифм с защитой от нулей
    return std::log((p > eps) ? p : eps);
}

void MarkovChain1::train(const std::vector<std::vector<int>>& sequences) { // обучение цепи Маркова
    if (sequences.empty()) { // если последовательности пустые, то выбрасываем исключение
        throw std::invalid_argument("MarkovChain1::train: empty sequences");
    }

    std::vector<double> piCount(M_, 0.0); // счетчик начальных вероятностей
    std::vector<std::vector<double>> count(M_, std::vector<double>(M_, 0.0)); // счетчик переходов
    std::vector<double> rowSum(M_, 0.0); // сумма переходов для каждого состояния

    for (const auto& seq : sequences) { // проходим по всем последовательностям
        if (seq.empty()) continue; // если последовательность пустая, то пропускаем
        const int s0 = seq[0]; // первое состояние
        if (s0 >= 0 && s0 < M_) piCount[s0] += 1.0; // увеличиваем счетчик начальных вероятностей

        for (std::size_t t = 1; t < seq.size(); ++t) { // проходим по всем состояниям в последовательности
            const int a = seq[t - 1]; // предыдущее состояние
            const int b = seq[t]; // текущее состояние
            if (a < 0 || a >= M_ || b < 0 || b >= M_) continue; // если состояние в нашем рабочем диапазоне, то пропускаем
            count[a][b] += 1.0; // увеличиваем счетчик переходов
            rowSum[a] += 1.0; // увеличиваем сумму переходов для предыдущего состояния
        }
    }

    // π: частоты первых символов (MLE).
    double startSum = 0.0;
    for (int i = 0; i < M_; ++i) startSum += piCount[i];
    if (startSum <= 0.0) {
        // Если не нашли ни одного валидного старта, остаёмся на равномерном π.
        pi_.assign(M_, 1.0 / static_cast<double>(M_));
    } else {
        for (int i = 0; i < M_; ++i) {
            pi_[i] = piCount[i] / startSum;
        }
    }

    // A: сглаживание Лапласа, чтобы не было нулевых переходов.
    for (int i = 0; i < M_; ++i) {
        const double den = rowSum[i] + static_cast<double>(M_); // сумма переходов для предыдущего состояния + количество состояний
        for (int j = 0; j < M_; ++j) {
            A_[i][j] = (count[i][j] + 1.0) / den;
        }
    }
}

double MarkovChain1::logLikelihood(const std::vector<int>& seq) const {
    const int T = static_cast<int>(seq.size());
    if (T <= 0) return -1e300;

    // logP = logπ(q1) + Σ logA(q_{t-1}→q_t)
    double logp = 0.0; // логарифм вероятности
    const int s0 = seq[0]; // первое состояние
    if (s0 >= 0 && s0 < M_) logp += safeLog(pi_[s0]); // добавляем логарифм начальной вероятности
    else logp += safeLog(1.0 / static_cast<double>(M_)); // добавляем логарифм равномерного распределения

    for (int t = 1; t < T; ++t) { // проходим по всем состояниям в последовательности
        const int a = seq[t - 1]; // предыдущее состояние
        const int b = seq[t]; // текущее состояние
        if (a >= 0 && a < M_ && b >= 0 && b < M_) { // если состояние в нашем рабочем диапазоне, то добавляем логарифм перехода
            logp += safeLog(A_[a][b]);
        } else { // если состояние не в нашем рабочем диапазоне, то добавляем логарифм равномерного распределения
            logp += safeLog(1.0 / static_cast<double>(M_));
        }
    }
    return logp; // возвращаем логарифм вероятности
}

