/** @file benchmark.h
 *  @brief Common Iris training and measurement contract for model adapters.
 */
#ifndef RRN_BENCHMARK_H
#define RRN_BENCHMARK_H

#include <stdio.h>

#include "rrn/rrn_optimizer.h"

enum { BENCH_EPOCHS = 1000, BENCH_BATCH = 16, BENCH_TARGETS = 5 };

#define BENCH_SPLIT_SEED UINT64_C(51)
#define BENCH_SHUFFLE_SEED UINT64_C(0xa6c172e34b592d08)
#define BENCH_RATE 0.001f

/** @brief Predeclared condition; width and depth describe FFN only. */
typedef struct {
    const char *name;
    size_t width;
    size_t depth;
    size_t steps;
    float penalty;
    bool adaptive;
    bool validation_only;
} Condition;

/** @brief Parameter and scratch-memory facts of a compiled specialization. */
typedef struct {
    size_t parameters;
    size_t model_bytes;
    size_t gradient_bytes;
    size_t moments_bytes;
    size_t control_bytes;
    size_t trace_bytes;
    size_t backward_bytes;
    size_t inference_bytes;
} Model_Size;

/** @brief Norms and invalid-value counts outside the timed interval. */
typedef struct {
    double max_abs;
    double squared_norm;
    size_t nan_count;
    size_t inf_count;
} Numeric;

/**
 * @brief Adapters for live caller-owned model and optimizer objects.
 * Fixed models leave soft NULL; RRN adapters use it for diagnostic traces.
 */
typedef struct {
    Model_Size size;
    double (*backward)(void *, Dataset *, size_t);
    void (*update)(void *, size_t);
    void (*inspect)(const void *, size_t, Numeric *, Numeric *);
    void (*snapshot)(const void *, void *);
    RRN_Result (*infer)(const void *, const float *);
    double (*observe)(const void *, const Dataset_Record *);
    void (*soft)(const void *, const Dataset_Record *, RRN_Trace *);
} Model_Ops;

/** @brief Caller-owned scores that survive the optimizer's lifetime. */
typedef struct {
    size_t best_epoch;
    size_t best_accuracy_epoch;
    size_t reached[BENCH_TARGETS];
    double reached_seconds[BENCH_TARGETS];
    double best_loss;
    double best_accuracy;
    double training_seconds;
    double peak_mib;
    double activation_max;
    Numeric gradient;
} Learning;

/** @brief Add an observed scalar and record invalid values separately. */
void numeric_add(Numeric *stats, float value);

/**
 * @brief Train and snapshot two models in valid caller-owned storage.
 * @param data Owned data with a freshly initialized shuffle stream.
 * @return True when training and measurement completed.
 */
bool benchmark_train(const Condition *condition, const Model_Ops *ops,
        Dataset *data, void *optimizer, void *final, void *best,
        Learning *learning);

/** @brief Run final evaluation and timing after the optimizer has died. */
bool benchmark_finish(const Condition *condition, const Model_Ops *ops,
        const Dataset *data, const void *final, const void *best,
        const Learning *learning);

/** @brief Execute an RRN condition using caller-owned, freshly loaded data. */
bool run_rrn(const Condition *condition, uint64_t seed, Dataset *data);

#endif
