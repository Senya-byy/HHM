#pragma once

// config.h — параметры эксперимента (из ТЗ).

namespace cfg {

// Обучающие сессии Анны.
constexpr int TRAIN_SESSIONS_PER_USER = 30;

// Тестовые сессии Анны (свои).
constexpr int TEST_OWN_SESSIONS = 20;

// Тестовые сессии каждого чужого (итого чужих: 2 * TEST_IMP_SESSIONS).
constexpr int TEST_IMP_SESSIONS = 20;

// Длина последовательности.
constexpr int SEQ_LENGTH = 100;

// HMM: число скрытых состояний.
constexpr int HMM_N_STATES = 4;

// HMM: число EM-итераций (Баума–Уэлча).
constexpr int HMM_EM_ITERATIONS = 50;

// Seed (воспроизводимость).
constexpr unsigned int RANDOM_SEED = 12345u;

// Алфавит для цепей Маркова после квантования (M=81).
constexpr int DISCRETE_ALPHABET_SIZE = 81;

// Шаг перебора порога при поиске EER (в единицах logP).
constexpr double THRESHOLD_STEP = 0.1;

} // namespace cfg
