#pragma once

#include <vector>

// MarkovChain2 — марковская цепь 2-го порядка (пары символов), score = logP.
class MarkovChain2 final {
public:
    explicit MarkovChain2(int alphabetSize);

    void train(const std::vector<std::vector<int>>& sequences);

    // log P(seq)
    double logLikelihood(const std::vector<int>& seq) const;

private:
    int M_ = 0;
    int S_ = 0; // number of pair-states = M*M

    std::vector<double> piPair_;                // size S (initial distribution over pairs)
    std::vector<std::vector<double>> A2_;       // S x M, A2[pair][next]

    static int pairIndex(int a, int b, int M) { return a * M + b; }
    static double safeLog(double p, double eps = 1e-300);
};

