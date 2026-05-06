#include "MarkovChain2.h"

#include <cmath>
#include <stdexcept>

MarkovChain2::MarkovChain2(int alphabetSize)
    : M_(alphabetSize), // количество состояний
      S_(alphabetSize * alphabetSize) { // количество парных состояний = M*M
    if (M_ <= 1) { // если количество состояний меньше 1, то выбрасываем исключение
        throw std::invalid_argument("MarkovChain2: alphabetSize must be > 1");
    }
    piPair_.assign(S_, 1.0 / static_cast<double>(S_)); // предполагаем равномерное распределение
    A2_.assign(S_, std::vector<double>(M_, 1.0 / static_cast<double>(M_))); // предполагаем равномерное распределение
}

double MarkovChain2::safeLog(double p, double eps) { // логарифм с защитой от нулей
    return std::log((p > eps) ? p : eps);
}

void MarkovChain2::train(const std::vector<std::vector<int>>& sequences) {
    if (sequences.empty()) { // если последовательности пустые, то выбрасываем исключение
        throw std::invalid_argument("MarkovChain2::train: empty sequences");
    }

    std::vector<double> piCount(S_, 0.0); // счетчик начальных вероятностей
    std::vector<std::vector<double>> count(S_, std::vector<double>(M_, 0.0)); // счетчик переходов
    std::vector<double> rowSum(S_, 0.0); // сумма переходов для каждого парного состояния

    for (const auto& seq : sequences) { // проходим по всем последовательностям
        if (seq.size() < 2) continue; // если последовательность меньше 2, то пропускаем
        const int s0 = seq[0]; // первое состояние
        const int s1 = seq[1]; // второе состояние
        if (s0 >= 0 && s0 < M_ && s1 >= 0 && s1 < M_) { // если состояния в нашем рабочем диапазоне, то увеличиваем счетчик начальных вероятностей
            piCount[pairIndex(s0, s1, M_)] += 1.0; // увеличиваем счетчик начальных вероятностей
        }

        for (std::size_t t = 2; t < seq.size(); ++t) {
            const int a = seq[t - 2]; // предыдущее состояние
            const int b = seq[t - 1]; // текущее состояние
            const int c = seq[t]; // следующее состояние
            if (a < 0 || a >= M_ || b < 0 || b >= M_ || c < 0 || c >= M_) continue; // если состояния не в нашем рабочем диапазоне, то пропускаем
            const int p = pairIndex(a, b, M_); // индекс парного состояния
            count[p][c] += 1.0; // увеличиваем счетчик переходов
            rowSum[p] += 1.0; // увеличиваем сумму переходов для парного состояния
        }
    }

    // π: частоты первых пар (MLE), нормируем по числу валидных стартовых пар.
    double startSum = 0.0;
    for (int p = 0; p < S_; ++p) startSum += piCount[p];
    if (startSum <= 0.0) {
        // Если валидных стартовых пар нет, остаёмся на равномерном π.
        piPair_.assign(S_, 1.0 / static_cast<double>(S_));
    } else {
        for (int p = 0; p < S_; ++p) {
            piPair_[p] = piCount[p] / startSum; // вычисляем начальные вероятности
        }
    }

    // Сглаживание Лапласа.
    for (int p = 0; p < S_; ++p) {
        const double den = rowSum[p] + static_cast<double>(M_); // сумма переходов для парного состояния + количество состояний
        for (int c = 0; c < M_; ++c) {
            A2_[p][c] = (count[p][c] + 1.0) / den; // вычисляем переходные вероятности
        }
    }
}

double MarkovChain2::logLikelihood(const std::vector<int>& seq) const {
    const int T = static_cast<int>(seq.size()); // длина последовательности
    if (T <= 0) return -1e300; // если длина последовательности меньше 0, то возвращаем -inf
    if (T == 1) return safeLog(1.0 / static_cast<double>(M_)); // если длина последовательности равна 1, то возвращаем логарифм равномерного распределения

    double logp = 0.0; // логарифм вероятности
    const int s0 = seq[0]; // первое состояние
    const int s1 = seq[1]; // второе состояние
    if (s0 >= 0 && s0 < M_ && s1 >= 0 && s1 < M_) logp += safeLog(piPair_[pairIndex(s0, s1, M_)]); // добавляем логарифм начальной вероятности
    else logp += safeLog(1.0 / static_cast<double>(S_)); // добавляем логарифм равномерного распределения

    for (int t = 2; t < T; ++t) {
        const int a = seq[t - 2];
        const int b = seq[t - 1];
        const int c = seq[t];
        if (a >= 0 && a < M_ && b >= 0 && b < M_ && c >= 0 && c < M_) {
            // Переход: P(q_t | q_{t-2}, q_{t-1})
            logp += safeLog(A2_[pairIndex(a, b, M_)][c]);
        } else {
            logp += safeLog(1.0 / static_cast<double>(M_));
        }
    }

    return logp;
}

