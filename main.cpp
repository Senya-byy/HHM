// main.cpp — запуск эксперимента: данные → обучение → метрики → results.txt.

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "config.h"

#include "DataGenerator.h"
#include "HMM.h"
#include "MarkovChain1.h"
#include "MarkovChain2.h"
#include "Metrics.h"
#include "Quantizer.h"

namespace {

struct ModelReport final {
    std::string name;
    EerResult eer;
    double trainSeconds = 0.0;
    double avgVerifyMicros = 0.0;
};

// Среднее время одного вызова logLikelihood для цепи 1-го порядка (мкс).
// Сначала прогоняем все «свои» последовательности, потом все «чужие» — так проще читать.
static double avgVerifyMicrosMarkov1(
    const MarkovChain1& mc,
    const std::vector<std::vector<int>>& genuine,
    const std::vector<std::vector<int>>& impostor) {
    const int nG = static_cast<int>(genuine.size());
    const int nI = static_cast<int>(impostor.size());
    const int reps = nG + nI;
    if (reps <= 0) return 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < nG; ++i) {
        (void)mc.logLikelihood(genuine[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < nI; ++i) {
        (void)mc.logLikelihood(impostor[static_cast<std::size_t>(i)]);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double totalMicros =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    return totalMicros / static_cast<double>(reps);
}

// То же для цепи 2-го порядка.
static double avgVerifyMicrosMarkov2(
    const MarkovChain2& mc,
    const std::vector<std::vector<int>>& genuine,
    const std::vector<std::vector<int>>& impostor) {
    const int nG = static_cast<int>(genuine.size());
    const int nI = static_cast<int>(impostor.size());
    const int reps = nG + nI;
    if (reps <= 0) return 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < nG; ++i) {
        (void)mc.logLikelihood(genuine[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < nI; ++i) {
        (void)mc.logLikelihood(impostor[static_cast<std::size_t>(i)]);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double totalMicros =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    return totalMicros / static_cast<double>(reps);
}

// Среднее время одного forward-прохода HMM (мкс).
static double avgVerifyMicrosHMM(
    const HMM& hmm,
    const std::vector<Sequence>& genuine,
    const std::vector<Sequence>& impostor) {
    const int nG = static_cast<int>(genuine.size());
    const int nI = static_cast<int>(impostor.size());
    const int reps = nG + nI;
    if (reps <= 0) return 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < nG; ++i) {
        (void)hmm.logLikelihoodForward(genuine[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < nI; ++i) {
        (void)hmm.logLikelihoodForward(impostor[static_cast<std::size_t>(i)]);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double totalMicros =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    return totalMicros / static_cast<double>(reps);
}

void writeModelSection(std::ostream& out, const ModelReport& r) {
    out << "--- " << r.name << " ---\n";
    out << "Порог (logP): " << std::fixed << std::setprecision(3) << r.eer.threshold << "\n";
    out << "FAR: " << std::setprecision(3) << r.eer.far << "  (" << (r.eer.far * 100.0) << "%)\n";
    out << "FRR: " << std::setprecision(3) << r.eer.frr << "  (" << (r.eer.frr * 100.0) << "%)\n";
    out << "EER ≈ " << std::setprecision(3) << (r.eer.eer * 100.0) << "%\n";
    out << "Время обучения: " << std::setprecision(6) << r.trainSeconds << " сек\n";
    out << "Время верификации (среднее): " << std::setprecision(3) << r.avgVerifyMicros << " мкс\n";
    out << "Логарифмы правдоподобия (logP):\n";
    out << "  Свои: mean=" << std::setprecision(3) << r.eer.genuine.mean
        << ", std=" << r.eer.genuine.stddev << "\n";
    out << "  Чужие: mean=" << std::setprecision(3) << r.eer.impostor.mean
        << ", std=" << r.eer.impostor.stddev << "\n\n";
}

} // namespace

int main() {
    std::cout << "Generating data...\n";
    // (ТЗ) Генерируем синтетические данные в памяти.
    DataGenerator gen(cfg::RANDOM_SEED);
    const Dataset ds = gen.generateDataset(cfg::TRAIN_SESSIONS_PER_USER,
                                          cfg::TEST_OWN_SESSIONS,
                                          cfg::TEST_IMP_SESSIONS,
                                          cfg::SEQ_LENGTH);

    // (ТЗ) Дискретизация для цепей Маркова:
    // границы квантования вычисляем только по train Анны.
    Quantizer q;
    q.fit(ds.trainLegit);

    std::vector<std::vector<int>> trainDiscrete;
    trainDiscrete.reserve(ds.trainLegit.size());
    for (const auto& seq : ds.trainLegit) trainDiscrete.push_back(q.encodeSequence(seq));

    std::vector<std::vector<int>> testGenuineDiscrete;
    testGenuineDiscrete.reserve(ds.testGenuine.size());
    for (const auto& seq : ds.testGenuine) testGenuineDiscrete.push_back(q.encodeSequence(seq));

    std::vector<std::vector<int>> testImpostorDiscrete;
    testImpostorDiscrete.reserve(ds.testImpostor.size());
    for (const auto& seq : ds.testImpostor) testImpostorDiscrete.push_back(q.encodeSequence(seq));

    // -----------------------
    // Markov chain (1st order)
    // -----------------------
    std::cout << "Training Markov chain (1st order)...\n";
    MarkovChain1 mc1(cfg::DISCRETE_ALPHABET_SIZE);
    ModelReport rep1;
    rep1.name = "Марковская цепь 1-го порядка";
    {
        // Замер времени обучения (сек).
        const auto t0 = std::chrono::steady_clock::now();
        mc1.train(trainDiscrete);
        const auto t1 = std::chrono::steady_clock::now();
        rep1.trainSeconds = std::chrono::duration<double>(t1 - t0).count();
    }

    std::cout << "Evaluating Markov chain (1st order)...\n";
    std::vector<double> sG1, sI1;
    sG1.reserve(ds.testGenuine.size());
    sI1.reserve(ds.testImpostor.size());
    for (const auto& seq : testGenuineDiscrete) sG1.push_back(mc1.logLikelihood(seq));
    for (const auto& seq : testImpostorDiscrete) sI1.push_back(mc1.logLikelihood(seq));
    rep1.eer = Metrics::findEer(sG1, sI1, cfg::THRESHOLD_STEP);
    rep1.avgVerifyMicros = avgVerifyMicrosMarkov1(mc1, testGenuineDiscrete, testImpostorDiscrete);

    // -----------------------
    // Markov chain (2nd order)
    // -----------------------
    std::cout << "Training Markov chain (2nd order)...\n";
    MarkovChain2 mc2(cfg::DISCRETE_ALPHABET_SIZE);
    ModelReport rep2;
    rep2.name = "Марковская цепь 2-го порядка";
    {
        const auto t0 = std::chrono::steady_clock::now();
        mc2.train(trainDiscrete);
        const auto t1 = std::chrono::steady_clock::now();
        rep2.trainSeconds = std::chrono::duration<double>(t1 - t0).count();
    }

    std::cout << "Evaluating Markov chain (2nd order)...\n";
    std::vector<double> sG2, sI2;
    sG2.reserve(ds.testGenuine.size());
    sI2.reserve(ds.testImpostor.size());
    for (const auto& seq : testGenuineDiscrete) sG2.push_back(mc2.logLikelihood(seq));
    for (const auto& seq : testImpostorDiscrete) sI2.push_back(mc2.logLikelihood(seq));
    rep2.eer = Metrics::findEer(sG2, sI2, cfg::THRESHOLD_STEP);
    rep2.avgVerifyMicros = avgVerifyMicrosMarkov2(mc2, testGenuineDiscrete, testImpostorDiscrete);

    // -----------------------
    // Continuous HMM
    // -----------------------
    std::cout << "Training continuous HMM...\n";
    std::mt19937 hmmRng(cfg::RANDOM_SEED);
    HMM hmm(cfg::HMM_N_STATES);
    ModelReport rep3;
    rep3.name = "HMM (непрерывный)";
    {
        const auto t0 = std::chrono::steady_clock::now();
        hmm.initializeFromData(ds.trainLegit, hmmRng);
        hmm.trainBaumWelch(ds.trainLegit, cfg::HMM_EM_ITERATIONS, /*covarianceFloor=*/1e-3);
        const auto t1 = std::chrono::steady_clock::now();
        rep3.trainSeconds = std::chrono::duration<double>(t1 - t0).count();
    }

    std::cout << "Evaluating continuous HMM...\n";
    std::vector<double> sG3, sI3;
    sG3.reserve(ds.testGenuine.size());
    sI3.reserve(ds.testImpostor.size());
    for (const auto& seq : ds.testGenuine) sG3.push_back(hmm.logLikelihoodForward(seq));
    for (const auto& seq : ds.testImpostor) sI3.push_back(hmm.logLikelihoodForward(seq));
    rep3.eer = Metrics::findEer(sG3, sI3, cfg::THRESHOLD_STEP);
    rep3.avgVerifyMicros = avgVerifyMicrosHMM(hmm, ds.testGenuine, ds.testImpostor);

    // -----------------------
    // Report
    // -----------------------
    std::cout << "Writing results.txt...\n";
    // (ТЗ) Отчёт должен быть в results.txt.
    std::ofstream out("results.txt");
    if (!out) {
        std::cerr << "Не удалось открыть results.txt для записи.\n";
        return 1;
    }

    out << "=== Эксперимент: Сравнение алгоритмов верификации ===\n";
    out << "Параметры:\n";
    out << "  Длина последовательности: " << cfg::SEQ_LENGTH << "\n";
    out << "  Обучающих сессий: " << cfg::TRAIN_SESSIONS_PER_USER
        << ", тестовых своих: " << cfg::TEST_OWN_SESSIONS
        << ", чужих: " << (2 * cfg::TEST_IMP_SESSIONS) << "\n";
    out << "  HMM: количество состояний N=" << cfg::HMM_N_STATES
        << ", итераций EM=" << cfg::HMM_EM_ITERATIONS << "\n";
    out << "  Seed: " << cfg::RANDOM_SEED << "\n";
    out << "  Дискретизация: 4 признака, 3 уровня -> алфавит M=" << cfg::DISCRETE_ALPHABET_SIZE << "\n";
    out << "  Границы по train Анны (p10/p90):\n";
    out << "    v:  [" << q.p10()[0] << ", " << q.p90()[0] << "]\n";
    out << "    dt: [" << q.p10()[1] << ", " << q.p90()[1] << "]\n";
    out << "    d:  [" << q.p10()[2] << ", " << q.p90()[2] << "]\n";
    out << "    θ:  [" << q.p10()[3] << ", " << q.p90()[3] << "]\n\n";

    writeModelSection(out, rep1);
    writeModelSection(out, rep2);
    writeModelSection(out, rep3);

    out << "Сравнительная таблица:\n";
    out << "| Модель          | EER (%) | Время обучения (с) | Время вер. (мкс) |\n";
    out << "|-----------------|---------|--------------------|------------------|\n";
    out << "| Цепь 1 порядка  | " << std::fixed << std::setprecision(3) << (rep1.eer.eer * 100.0)
        << "   | " << std::setprecision(6) << rep1.trainSeconds
        << "              | " << std::setprecision(3) << rep1.avgVerifyMicros << "             |\n";
    out << "| Цепь 2 порядка  | " << std::fixed << std::setprecision(3) << (rep2.eer.eer * 100.0)
        << "   | " << std::setprecision(6) << rep2.trainSeconds
        << "              | " << std::setprecision(3) << rep2.avgVerifyMicros << "             |\n";
    out << "| HMM             | " << std::fixed << std::setprecision(3) << (rep3.eer.eer * 100.0)
        << "   | " << std::setprecision(6) << rep3.trainSeconds
        << "              | " << std::setprecision(3) << rep3.avgVerifyMicros << "             |\n";

    out << "\nОценка вычислительной сложности (теоретически):\n";
    out << "  Цепь 1: O(T * M^2) обучение (по ТЗ), O(T) верификация.\n";
    out << "  Цепь 2: O(T * M^3) обучение (по ТЗ), O(T) верификация.\n";
    out << "  HMM: O(T * N^2) forward, обучение ~ O(T * N^2 * iter).\n";

    std::cout << "Done.\n";
    return 0;
}
