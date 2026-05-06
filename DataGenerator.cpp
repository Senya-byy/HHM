#include "DataGenerator.h"

#include <cmath>

// DataGenerator.cpp — реализация генерации синтетических данных.
DataGenerator::DataGenerator(unsigned int seed)
    : rng_(seed) {
    // Профили пользователей из ТЗ (μ и σ для каждого признака).

    anna_.name = "Anna (legit)";
    anna_.muV = 120;   anna_.sigmaV = 30;
    anna_.muDt = 0.40; anna_.sigmaDt = 0.10;
    anna_.muDur = 0.10; anna_.sigmaDur = 0.03;
    anna_.muAngle = 90; anna_.sigmaAngle = 20;

    boris_.name = "Boris (impostor)";
    boris_.muV = 200;  boris_.sigmaV = 50;
    boris_.muDt = 0.25; boris_.sigmaDt = 0.08;
    boris_.muDur = 0.07; boris_.sigmaDur = 0.02;
    boris_.muAngle = 100; boris_.sigmaAngle = 30;

    clara_.name = "Clara (impostor)";
    clara_.muV = 80;   clara_.sigmaV = 20;
    clara_.muDt = 0.60; clara_.sigmaDt = 0.15;
    clara_.muDur = 0.15; clara_.sigmaDur = 0.04;
    clara_.muAngle = 80; clara_.sigmaAngle = 15;
}

double DataGenerator::clamp(double x, double lo, double hi) { // обрезка значения по границам
    if (x < lo) return lo; // если значение меньше нижней границы, то возвращаем нижнюю границу
    if (x > hi) return hi; // если значение больше верхней границы, то возвращаем верхнюю границу
    return x; // возвращаем значение
}

double DataGenerator::wrapAngleDeg(double a) { // угол приводим к [0, 360)
    a = std::fmod(a, 360.0);
    if (a < 0.0) a += 360.0;
    return a;
}

Sequence DataGenerator::generateSequence(const UserProfile& p, int length) {
    // генерация одной сессии длины length.
    std::normal_distribution<double> nv(p.muV, p.sigmaV);
    std::normal_distribution<double> ndt(p.muDt, p.sigmaDt);
    std::normal_distribution<double> ndur(p.muDur, p.sigmaDur);
    std::normal_distribution<double> nang(p.muAngle, p.sigmaAngle);

    Sequence seq;
    seq.reserve(static_cast<std::size_t>(length));
    for (int t = 0; t < length; ++t) {
        Sample s;
        // обрезка по границам 
        s.v = clamp(nv(rng_), 10.0, 400.0);
        s.dt = clamp(ndt(rng_), 0.05, 2.0);
        s.duration = clamp(ndur(rng_), 0.02, 0.5);
        s.angle = wrapAngleDeg(nang(rng_));
        seq.push_back(s);
    }
    return seq;
}

Dataset DataGenerator::generateDataset(int trainSessionsPerUser,
                                       int testOwnSessions,
                                       int testImpSessions,
                                       int seqLength) {
    Dataset ds;
    // Train: только Анна.
    ds.trainLegit.reserve(static_cast<std::size_t>(trainSessionsPerUser));
    for (int i = 0; i < trainSessionsPerUser; ++i) {
        ds.trainLegit.push_back(generateSequence(anna_, seqLength));
    }

    // Test genuine: Анна.
    ds.testGenuine.reserve(static_cast<std::size_t>(testOwnSessions));
    for (int i = 0; i < testOwnSessions; ++i) {
        ds.testGenuine.push_back(generateSequence(anna_, seqLength));
    }

    // Test impostor: Борис + Клара.
    ds.testImpostor.reserve(static_cast<std::size_t>(2 * testImpSessions));
    for (int i = 0; i < testImpSessions; ++i) {
        ds.testImpostor.push_back(generateSequence(boris_, seqLength));
        ds.testImpostor.push_back(generateSequence(clara_, seqLength));
    }
    return ds;
}

