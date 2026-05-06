//
//  HMM.h
//  КурсоваяHMM
//
//  Created by Арсений Оглезнев on 24.04.2026.
//

#pragma once

#include <array>
#include <vector>
#include <random>

#include "Observation.h"

// HMM — скрытая марковская модель с гауссовской эмиссией (μ и Σ), обучение Baum–Welch.
class HMM final {
public:
    using Sequence = std::vector<Observation>;

    explicit HMM(int numStates);

    int numStates() const noexcept { return N_; }
    int dim() const noexcept { return D_; }

    // Инициализация параметров (π, A, μ, Σ) по обучающим данным.
    void initializeFromData(const std::vector<Sequence>& sequences, std::mt19937& rng);

    // Forward в log-space: возвращает log P(X | λ).
    double logLikelihoodForward(const Sequence& x) const;

    // То же самое, но "нормировано" на длину:
    // avgLogLikelihood = logP(X|λ) / T
    // Это удобно для верификации, потому что порог становится менее зависимым от длины последовательности.
    double avgLogLikelihoodForward(const Sequence& x) const;

    // Baum–Welch (EM): обновляет A, π, μ, Σ.
    void trainBaumWelch(const std::vector<Sequence>& sequences,
                        int numIterations,
                        double covarianceFloor = 1e-3);

    // Верификация по avg logP (не используется в основном отчёте, но оставлено для демо).
    bool verify(const Sequence& x, double threshold) const;

    // (Опционально) Витерби: наиболее вероятная последовательность скрытых состояний.
    // Возвращает индексы состояний длины T (T = x.size()).
    std::vector<int> viterbi(const Sequence& x) const;

private:
    int N_ = 0; // число скрытых состояний
    int D_ = Observation::kDim; // размерность наблюдения (4)

    using Matrix4 = std::array<std::array<double, Observation::kDim>, Observation::kDim>;

    // Параметры модели.
    std::vector<std::vector<double>> A_;              // N×N
    std::vector<double> pi_;                          // N
    std::vector<std::array<double, Observation::kDim>> mu_;   // N×D
    std::vector<Matrix4> cov_;                                // N×D×D (Σ)

    // Численно устойчивое вычисление log(sum(exp(logVals))).
    static double logSumExp(const std::vector<double>& logVals);

    // log N(x | μ_i, Σ_i)
    double logEmissionProb(int state, const Observation& obs) const;

    // Подготовка: log(A) и log(pi) (с защитой от log(0)).
    static double safeLog(double p, double eps = 1e-300);
};

