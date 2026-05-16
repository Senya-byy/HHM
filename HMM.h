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

    void initializeFromData(const std::vector<Sequence>& sequences, std::mt19937& rng);

    double logLikelihoodForward(const Sequence& x) const;

    void trainBaumWelch(const std::vector<Sequence>& sequences,
                        int numIterations,
                        double covarianceFloor = 1e-3);

private:
    int N_ = 0; // число скрытых состояний
    int D_ = Observation::kDim; // размерность наблюдения (4)

    using Matrix4 = std::array<std::array<double, Observation::kDim>, Observation::kDim>;

    // Параметры модели.
    std::vector<std::vector<double>> A_;              // N×N
    std::vector<double> pi_;                          // N
    std::vector<std::array<double, Observation::kDim>> mu_;   // N×D
    std::vector<Matrix4> cov_;                                // N×D×D (Σ)

    void fillLogB(const Sequence& x, std::vector<std::vector<double>>& logB) const;
    double forwardLogLik(const std::vector<std::vector<double>>& logB,
                         std::vector<std::vector<double>>* logAlpha) const;

    // Численно устойчивое вычисление log(sum(exp(logVals))).
    static double logSumExp(const std::vector<double>& logVals);

    // log N(x | μ_i, Σ_i)
    double logEmissionProb(int state, const Observation& obs) const;

    // Подготовка: log(A) и log(pi) (с защитой от log(0)).
    static double safeLog(double p, double eps = 1e-300);
};
