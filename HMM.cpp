// HMM.cpp — реализация HMM (forward/backward и обучение Baum–Welch).

#include "HMM.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace {

// Константы для формулы нормального распределения.
constexpr double kPi = 3.141592653589793238462643383279502884;
const double kLog2Pi = std::log(2.0 * kPi);

using Matrix4 = std::array<std::array<double, Observation::kDim>, Observation::kDim>;

// Вспомогательные функции для матриц 4×4.
Matrix4 makeZero4() {
    Matrix4 m{};
    for (int i = 0; i < Observation::kDim; ++i) {
        for (int j = 0; j < Observation::kDim; ++j) {
            m[i][j] = 0.0;
        }
    }
    return m;
}

Matrix4 makeIdentity4(double diag) {
    Matrix4 m = makeZero4();
    for (int i = 0; i < Observation::kDim; ++i) {
        m[i][i] = diag;
    }
    return m;
}

// Разложение Холецкого (Σ = L * L^T). Нужно для |Σ| и (x-μ)^T Σ^{-1} (x-μ).
bool cholesky4(const Matrix4& A, Matrix4& L, double eps = 1e-12) {
    L = makeZero4();
    for (int i = 0; i < Observation::kDim; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i][j];
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) {
                if (sum <= eps) return false;
                L[i][j] = std::sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }
    return true;
}

// Решение L*y=b (L — нижнетреугольная).
std::array<double, Observation::kDim> solveLower4(const Matrix4& L,
                                                  const std::array<double, Observation::kDim>& b) {
    std::array<double, Observation::kDim> y{};
    for (int i = 0; i < Observation::kDim; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
        y[i] = sum / L[i][i];
    }
    return y;
}

// Важно: forward/backward считаем в log-space (иначе вероятности быстро уйдут в 0).

// Нормализация вектора вероятностей так, чтобы сумма = 1.
// Защита: если сумма почти 0, делаем равномерное распределение.
void normalizeProbabilities(std::vector<double>& p, double eps = 1e-12) {
    double sum = 0.0;              // сумма элементов (нужна, чтобы поделить и получить сумму=1)
    for (double v : p) sum += v;   // обычная сумма
    if (sum <= eps) {
        // Если сумма очень маленькая, значит распределение "плохое" (почти всё нули).
        // Тогда безопаснее принудительно сделать его равномерным.
        const double uniform = 1.0 / static_cast<double>(p.size());
        for (double& v : p) v = uniform; // p[i] = 1/size
        return;
    }
    // Нормализация: делим каждый элемент на сумму.
    for (double& v : p) v /= sum;
}

// Нормализация каждой строки матрицы вероятностей (строки суммируются в 1).
void normalizeRows(std::vector<std::vector<double>>& A, double eps = 1e-12) {
    for (auto& row : A) normalizeProbabilities(row, eps); // каждую строку делаем распределением
}

} // namespace

std::string Observation::toString() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{v=" << v
        << ", dt=" << dt
        << ", duration=" << duration
        << ", angle=" << angle
        << "}";
    return oss.str();
}

HMM::HMM(int numStates) : N_(numStates) {
    if (N_ <= 0) {
        throw std::invalid_argument("HMM: numStates must be > 0");
    }

    // Инициализируем структуры правильных размеров.
    // A_ и pi_ должны быть распределениями вероятностей.
    // Для простого старта задаём их равномерными (потом будет инициализация по данным/EM).
    A_.assign(N_, std::vector<double>(N_, 1.0 / static_cast<double>(N_))); // инициализируем массив переходных вероятностей
    pi_.assign(N_, 1.0 / static_cast<double>(N_)); // инициализируем массив начальных вероятностей
    mu_.assign(N_, {}); // инициализируем массив средних значений
    cov_.assign(N_, makeIdentity4(1.0)); // инициализируем массив ковариаций
}

double HMM::safeLog(double p, double eps) {
    // log(0) = -inf и часто ломает вычисления.
    // Поэтому "снизу" ограничиваем вероятность: max(p, eps).
    return std::log((p > eps) ? p : eps);
}

double HMM::logSumExp(const std::vector<double>& logVals) {
    // Устойчивая сумма в логах: m + log(Σ exp(a_i - m)).
    if (logVals.empty()) return -std::numeric_limits<double>::infinity();

    double m = -std::numeric_limits<double>::infinity(); // максимум среди logVals
    for (double v : logVals) m = std::max(m, v);          // ищем максимум
    if (!std::isfinite(m)) return m; // если все -inf, то сумма тоже -inf

    double sum = 0.0;                         // sum_i exp(a_i - m)
    for (double v : logVals) sum += std::exp(v - m); // exp(...) в пределах (0..1]
    return m + std::log(sum);                 // возвращаем обратно в логарифмах
}

double HMM::logEmissionProb(int state, const Observation& obs) const {
    // log N(x; μ, Σ) = -1/2 [k log(2π) + log|Σ| + (x-μ)^T Σ^{-1} (x-μ)]
    const auto x = obs.asVector();
    const auto& mu = mu_[state];
    const auto& cov = cov_[state];

    std::array<double, Observation::kDim> diff{};
    for (int d = 0; d < D_; ++d) diff[d] = x[d] - mu[d];

    Matrix4 L{};
    if (!cholesky4(cov, L)) {
        // Если Σ почти вырождена — чуть увеличиваем диагональ и пробуем ещё раз.
        Matrix4 covJ = cov;
        for (int i = 0; i < D_; ++i) covJ[i][i] += 1e-6;
        if (!cholesky4(covJ, L)) {
            // Совсем плохая матрица — возвращаем очень маленькую плотность.
            return -1e300;
        }
    }

    // log|Σ| = 2 * sum(log(diag(L)))
    double logDet = 0.0;
    for (int i = 0; i < D_; ++i) {
        const double d = L[i][i];
        logDet += 2.0 * std::log((d > 1e-300) ? d : 1e-300);
    }

    // Mahalanobis term: diff^T Σ^{-1} diff = || y ||^2 where L y = diff
    const auto y = solveLower4(L, diff);
    double quad = 0.0;
    for (int i = 0; i < D_; ++i) quad += y[i] * y[i];

    return -0.5 * (static_cast<double>(D_) * kLog2Pi + logDet + quad);
}

void HMM::initializeFromData(const std::vector<Sequence>& sequences, std::mt19937& rng) {
    // Глобальная статистика → стартовые параметры.
    std::array<double, Observation::kDim> mean{};
    std::array<double, Observation::kDim> meanSq{};
    mean.fill(0.0);
    meanSq.fill(0.0);

    std::size_t count = 0;
    for (const auto& seq : sequences) {
        for (const auto& o : seq) {
            const auto x = o.asVector();
            for (int d = 0; d < D_; ++d) {
                mean[d] += x[d];           // сумма x
                meanSq[d] += x[d] * x[d];  // сумма x^2
            }
            ++count;
        }
    }

    if (count == 0) {
        throw std::invalid_argument("initializeFromData: empty training data");
    }

    for (int d = 0; d < D_; ++d) {
        mean[d] /= static_cast<double>(count);   // E[x]
        meanSq[d] /= static_cast<double>(count); // E[x^2]
    }

    std::array<double, Observation::kDim> globalVar{};
    for (int d = 0; d < D_; ++d) {
        // Var(x) = E[x^2] - (E[x])^2
        const double v = meanSq[d] - mean[d] * mean[d];

        // Чуть "поднимаем" дисперсию снизу: это помогает старту EM не схлопнуться.
        globalVar[d] = std::max(v, 1e-2);
    }

    // Инициализация: π равномерно, A равномерно+шум, μ из данных, Σ диагональная.
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // pi
    pi_.assign(N_, 1.0 / static_cast<double>(N_));

    // A
    A_.assign(N_, std::vector<double>(N_, 0.0));
    for (int i = 0; i < N_; ++i) {
        for (int j = 0; j < N_; ++j) {
            A_[i][j] = (1.0 / static_cast<double>(N_)) + 1e-3 * u01(rng);
        }
    }
    normalizeRows(A_);

    // Flatten all observations for sampling initial mu.
    std::vector<Observation> pool;
    pool.reserve(count);
    for (const auto& seq : sequences) {
        for (const auto& o : seq) pool.push_back(o);
    }
    std::uniform_int_distribution<std::size_t> pick(0, pool.size() - 1);

    for (int i = 0; i < N_; ++i) {
        const auto x0 = pool[pick(rng)].asVector();
        for (int d = 0; d < D_; ++d) {
            mu_[i][d] = x0[d];
        }
        // Start with diagonal covariance based on global variances.
        cov_[i] = makeZero4();
        for (int d = 0; d < D_; ++d) cov_[i][d][d] = std::max(globalVar[d], 1e-2);
    }
}

double HMM::logLikelihoodForward(const Sequence& x) const {
    const int T = static_cast<int>(x.size());
    if (T == 0) return -std::numeric_limits<double>::infinity();

    // Forward в log-space.
    std::vector<std::vector<double>> logAlpha(T, std::vector<double>(N_, -std::numeric_limits<double>::infinity()));

    // t=0
    for (int i = 0; i < N_; ++i) {
        const double logPi = safeLog(pi_[i]);
        const double logB = logEmissionProb(i, x[0]);
        logAlpha[0][i] = logPi + logB;
    }

    // t=1..T-1
    for (int t = 1; t < T; ++t) {
        for (int j = 0; j < N_; ++j) {
            std::vector<double> terms;
            terms.reserve(N_);
            for (int i = 0; i < N_; ++i) {
                terms.push_back(logAlpha[t - 1][i] + safeLog(A_[i][j]));
            }
            logAlpha[t][j] = logEmissionProb(j, x[t]) + logSumExp(terms);
        }
    }

    // log P(X|λ) = logSumExp_i logAlpha[T-1][i]
    return logSumExp(logAlpha[T - 1]);
}

double HMM::avgLogLikelihoodForward(const Sequence& x) const {
    // "Средний" log-likelihood на один шаг:
    // score = logP(X|λ) / T
    //
    // Практический смысл:
    // - если сравнивать просто logP(X|λ), то при большей длине T значение обычно становится "более отрицательным"
    // - нормировка на T делает порог более стабильным между последовательностями разной длины
    const double ll = logLikelihoodForward(x);
    const double T = static_cast<double>(std::max<std::size_t>(1, x.size()));
    return ll / T;
}

void HMM::trainBaumWelch(const std::vector<Sequence>& sequences,
                         int numIterations,
                         double covarianceFloor) {
    if (sequences.empty()) {
        throw std::invalid_argument("trainBaumWelch: sequences is empty");
    }
    if (numIterations <= 0) return;

    const double epsProb = 1e-12; // защита от нулей для A/π

    for (int iter = 0; iter < numIterations; ++iter) {
        // EM: E-шаг (γ, ξ) → M-шаг (π, A, μ, Σ).
        // Здесь мы не храним gamma/xi целиком по всем последовательностям,
        // а копим "достаточные статистики" (sufficient statistics):
        // - для π: сумма gamma[0][i]
        // - для A: суммы xi по t
        // - для μ и σ²: взвешенные суммы gamma[t][i]*x_t и gamma[t][i]*x_t^2
        //
        // Так код проще и память меньше.
        std::vector<double> piAcc(N_, 0.0);
        std::vector<std::vector<double>> A_num(N_, std::vector<double>(N_, 0.0));
        std::vector<double> A_den(N_, 0.0);

        std::vector<std::array<double, Observation::kDim>> sumX(N_);
        std::vector<Matrix4> sumXXT(N_, makeZero4());
        std::vector<double> gammaSum(N_, 0.0);
        for (int i = 0; i < N_; ++i) {
            sumX[i].fill(0.0);
            sumXXT[i] = makeZero4();
        }

        for (const auto& x : sequences) {
            const int T = static_cast<int>(x.size());
            if (T == 0) continue;

            // Предварительно посчитаем logB[t][i] для ускорения.
            std::vector<std::vector<double>> logB(T, std::vector<double>(N_, 0.0));
            for (int t = 0; t < T; ++t) {
                // logB[t][i] = log P(x_t | q_t=i)
                for (int i = 0; i < N_; ++i) logB[t][i] = logEmissionProb(i, x[t]);
            }

            // Forward (log-space).
            std::vector<std::vector<double>> logAlpha(T, std::vector<double>(N_, -std::numeric_limits<double>::infinity()));
            // Инициализация t=0:
            // logAlpha[0][i] = log(pi[i]) + logB[0][i]
            for (int i = 0; i < N_; ++i) logAlpha[0][i] = safeLog(pi_[i]) + logB[0][i];
            for (int t = 1; t < T; ++t) {
                for (int j = 0; j < N_; ++j) {
                    std::vector<double> terms;
                    terms.reserve(N_);
                    for (int i = 0; i < N_; ++i) {
                        // Добавляем вклад пути, который в момент t-1 был в состоянии i,
                        // а затем сделал переход i->j.
                        terms.push_back(logAlpha[t - 1][i] + safeLog(A_[i][j]));
                    }
                    // logAlpha[t][j] = logB[t][j] + logSumExp_i( logAlpha[t-1][i] + logA[i][j] )
                    logAlpha[t][j] = logB[t][j] + logSumExp(terms);
                }
            }

            // logLik = log P(X|λ) = logSumExp_i logAlpha[T-1][i]
            const double logLik = logSumExp(logAlpha[T - 1]);

            // Backward (log-space).
            // beta[t][i] = P(x_{t+1}..x_{T-1} | q_t=i, λ)
            // В логах:
            // logBeta[t][i] = logSumExp_j( logA[i][j] + logB[j](x_{t+1}) + logBeta[t+1][j] )
            std::vector<std::vector<double>> logBeta(T, std::vector<double>(N_, -std::numeric_limits<double>::infinity()));
            // База backward на последнем шаге:
            // beta[T-1][i] = 1  => logBeta = 0
            for (int i = 0; i < N_; ++i) logBeta[T - 1][i] = 0.0;

            for (int t = T - 2; t >= 0; --t) {
                for (int i = 0; i < N_; ++i) {
                    std::vector<double> terms;
                    terms.reserve(N_);
                    for (int j = 0; j < N_; ++j) {
                        // P перехода i->j и эмиссия в t+1 и "хвост" beta
                        terms.push_back(safeLog(A_[i][j]) + logB[t + 1][j] + logBeta[t + 1][j]);
                    }
                    // logBeta[t][i] = logSumExp_j terms[j]
                    logBeta[t][i] = logSumExp(terms);
                }
            }

            // γ и ξ через exp(log(...) - logLik).
            // gamma[t][i] пропорционально alpha[t][i] * beta[t][i]
            // В логах:
            //   logGamma = logAlpha + logBeta - logLik
            // Затем возвращаемся в обычные вероятности через exp(…),
            // т.к. для обновлений параметров удобнее суммы именно в обычном виде.
            std::vector<std::vector<double>> gamma(T, std::vector<double>(N_, 0.0));
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < N_; ++i) {
                    // gamma[t][i] = exp( logAlpha[t][i] + logBeta[t][i] - logLik )
                    gamma[t][i] = std::exp(logAlpha[t][i] + logBeta[t][i] - logLik);
                }
            }

            // xi[t][i][j] = P(q_t=i, q_{t+1}=j | X, λ), t=0..T-2
            //
            // В логах:
            // logXi = logAlpha[t][i] + logA[i][j] + logB[t+1][j] + logBeta[t+1][j] - logLik
            for (int t = 0; t < T - 1; ++t) {
                for (int i = 0; i < N_; ++i) {
                    for (int j = 0; j < N_; ++j) {
                        const double logXi = logAlpha[t][i]
                                           + safeLog(A_[i][j])
                                           + logB[t + 1][j]
                                           + logBeta[t + 1][j]
                                           - logLik;
                        const double xiVal = std::exp(logXi);
                        // Эти суммы пойдут в обновление матрицы переходов A (M-шаг).
                        A_num[i][j] += xiVal;
                        A_den[i] += xiVal; // сумма по j и t
                    }
                }
            }

            // Накопление для π: gamma[0][i]
            for (int i = 0; i < N_; ++i) piAcc[i] += gamma[0][i];

            // Накопление для μ и Σ (полная ковариация):
            //
            // μ_i[d]  = ( sum_t gamma[t][i] * x_t[d] ) / ( sum_t gamma[t][i] )
            // Σ_i = ( sum_t gamma[t][i] * (x_t-μ_i)(x_t-μ_i)^T ) / ( sum_t gamma[t][i] )
            //
            for (int t = 0; t < T; ++t) {
                const auto xv = x[t].asVector();
                for (int i = 0; i < N_; ++i) {
                    const double g = gamma[t][i];
                    gammaSum[i] += g; // знаменатель для μ/σ² состояния i
                    for (int d = 0; d < D_; ++d) {
                        sumX[i][d] += g * xv[d];
                    }
                    for (int a = 0; a < D_; ++a) {
                        for (int b = 0; b < D_; ++b) {
                            sumXXT[i][a][b] += g * xv[a] * xv[b];
                        }
                    }
                }
            }
        }

        // M-шаг: обновление π, A, μ, Σ.

        // π из gamma на первом шаге.
        pi_ = piAcc;
        // Защита: не даём вероятностям стать 0, иначе safeLog будет давать -inf часто.
        for (double& p : pi_) p = std::max(p, epsProb);
        normalizeProbabilities(pi_);

        // A из ξ.
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                const double den = std::max(A_den[i], epsProb);
                // A[i][j] = (ожидаемое число переходов i->j) / (ожидаемое число переходов из i)
                A_[i][j] = std::max(A_num[i][j] / den, epsProb);
            }
        }
        normalizeRows(A_);

        // μ и Σ из γ.
        for (int i = 0; i < N_; ++i) {
            const double den = std::max(gammaSum[i], epsProb);

            // μ
            for (int d = 0; d < D_; ++d) {
                // μ[i][d] = sum gamma*x / sum gamma
                mu_[i][d] = sumX[i][d] / den;
            }

            // Σ = E[xx^T] - μ μ^T, then add floor to diagonal.
            cov_[i] = makeZero4();
            for (int a = 0; a < D_; ++a) {
                for (int b = 0; b < D_; ++b) {
                    cov_[i][a][b] = (sumXXT[i][a][b] / den) - (mu_[i][a] * mu_[i][b]);
                }
            }
            for (int d = 0; d < D_; ++d) {
                // Регуляризация: не даём Σ стать вырожденной.
                cov_[i][d][d] = std::max(cov_[i][d][d], covarianceFloor);
            }
        }

    }
}

bool HMM::verify(const Sequence& x, double threshold) const {
    // Сравниваем "нормированный" скор:
    // score = logP(X|λ) / T
    //
    // Тогда threshold тоже должен быть в тех же единицах.
    const double score = avgLogLikelihoodForward(x); // score = logP/T
    return score >= threshold;                       // сравнение с порогом
}

std::vector<int> HMM::viterbi(const Sequence& x) const {
    // Витерби в log-space:
    // delta[t][j] = max_i delta[t-1][i] + logA[i][j] + logB[t][j]
    // psi[t][j]   = argmax_i ...
    const int T = static_cast<int>(x.size());
    if (T == 0) return {};

    std::vector<std::vector<double>> delta(T, std::vector<double>(N_, -std::numeric_limits<double>::infinity()));
    std::vector<std::vector<int>> psi(T, std::vector<int>(N_, -1));

    for (int i = 0; i < N_; ++i) {
        // Инициализация:
        // delta[0][i] = log(pi[i]) + logB(i, x0)
        delta[0][i] = safeLog(pi_[i]) + logEmissionProb(i, x[0]);
    }

    for (int t = 1; t < T; ++t) {
        for (int j = 0; j < N_; ++j) {
            double best = -std::numeric_limits<double>::infinity();
            int bestIdx = -1;
            for (int i = 0; i < N_; ++i) {
                const double s = delta[t - 1][i] + safeLog(A_[i][j]); // кандидат на лучший путь
                if (s > best) {
                    best = s;
                    bestIdx = i;
                }
            }
            // Добавляем эмиссию в состоянии j на шаге t.
            delta[t][j] = best + logEmissionProb(j, x[t]);
            // Запоминаем, из какого i пришли в j (для восстановления пути).
            psi[t][j] = bestIdx;
        }
    }

    // Восстановление пути
    int lastState = 0;
    {
        double best = delta[T - 1][0];
        for (int i = 1; i < N_; ++i) {
            if (delta[T - 1][i] > best) {
                best = delta[T - 1][i];
                lastState = i;
            }
        }
    }

    std::vector<int> path(T, 0);
    path[T - 1] = lastState;
    for (int t = T - 2; t >= 0; --t) {
        // Идём назад по psi и восстанавливаем оптимальный путь.
        path[t] = psi[t + 1][path[t + 1]];
        if (path[t] < 0) path[t] = 0; // защита на случай некорректной psi
    }
    return path;
}

