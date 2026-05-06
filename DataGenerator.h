#pragma once

#include <random>
#include <string>
#include <vector>

#include "Observation.h"

// DataGenerator — генерация синтетических сессий (Анна/Борис/Клара)
struct UserProfile final {
    std::string name;
    double muV = 0.0, sigmaV = 1.0;
    double muDt = 0.0, sigmaDt = 1.0;
    double muDur = 0.0, sigmaDur = 1.0;
    double muAngle = 0.0, sigmaAngle = 1.0;
};

struct Dataset final {
    // Обучение: только Анна.
    std::vector<Sequence> trainLegit;

    // Тест: свои Анны + чужие (Борис и Клара).
    std::vector<Sequence> testGenuine;
    std::vector<Sequence> testImpostor;
};

class DataGenerator final { // класс для генерации синтетических сессий (Анна/Борис/Клара)
public:
    explicit DataGenerator(unsigned int seed);

    const UserProfile& anna() const noexcept { return anna_; }
    const UserProfile& boris() const noexcept { return boris_; }
    const UserProfile& clara() const noexcept { return clara_; }

    Sequence generateSequence(const UserProfile& profile, int length);

    // формирует датасет
    Dataset generateDataset(int trainSessionsPerUser,
                            int testOwnSessions,
                            int testImpSessions,
                            int seqLength);

private:
    std::mt19937 rng_; // генератор случайных чисел

    UserProfile anna_; // профиль Анны
    UserProfile boris_; // профиль Бориса
    UserProfile clara_; // профиль Клары

    static double clamp(double x, double lo, double hi); // обрезка значения по границам
    static double wrapAngleDeg(double a); // угол приводим к [0, 360)
};

