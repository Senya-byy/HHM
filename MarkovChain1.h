#pragma once

#include <vector>

// MarkovChain1 — марковская цепь 1-го порядка (π и A), score = logP.
class MarkovChain1 final {
public:
    explicit MarkovChain1(int alphabetSize);

    void train(const std::vector<std::vector<int>>& sequences);

    // log P(seq)
    double logLikelihood(const std::vector<int>& seq) const;

private:
    int M_ = 0;
    std::vector<double> pi_;                 // size M
    std::vector<std::vector<double>> A_;     // M x M

    static double safeLog(double p, double eps = 1e-300);
};

