/** @file benchmark.h @brief Shared experiment measurements and model adapter. */
#ifndef FMA_BENCHMARK_H
#define FMA_BENCHMARK_H

#include <stdio.h>
#include "dataset/dataset.h"

enum { BENCH_EPOCHS = 1000, BENCH_BATCH = 16, BENCH_TARGETS = 5 };
#define BENCH_SPLIT_SEED UINT64_C(51)
#define BENCH_SHUFFLE_SEED UINT64_C(0xa6c172e34b592d08)
#define BENCH_RATE 0.001f

extern size_t benchmark_epochs;

/** @brief Test access is controlled by the process orchestrator. */
typedef struct {
    bool validation_only;
} Condition;

/** @brief Algorithmic model and work buffers in bytes unless noted. */
typedef struct {
    size_t parameters, model_bytes, gradient_bytes, moments_bytes;
    size_t control_bytes, trace_bytes, backward_bytes, inference_bytes;
} Model_Size;

/** @brief Scalar diagnostic values outside the timed interval. */
typedef struct {
    double max_abs, squared_norm;
    size_t nan_count, inf_count;
} Numeric;

typedef void (*Predict)(const void *, const float *, float *);

/** @brief Callback arguments refer to live caller-owned model storage. */
typedef struct {
    Model_Size size;
    double (*backward)(void *, Dataset *, size_t);
    void (*update)(void *, size_t);
    void (*inspect)(const void *, size_t, Numeric *, Numeric *);
    void (*snapshot)(const void *, void *);
    Predict infer;
    Predict direct;
    double (*observe)(const void *, const Dataset_Record *);
} Model_Ops;

/** @brief Scores and times surviving the optimizer's lifetime. */
typedef struct {
    size_t best_epoch, best_accuracy_epoch, reached[BENCH_TARGETS];
    double reached_seconds[BENCH_TARGETS];
    double best_loss, best_accuracy, training_seconds, peak_mib, activation_max;
    Numeric gradient;
} Learning;

/** @brief Increment stability counters and finite moments. */
void numeric_add(Numeric *stats, float value);

/** @brief Train and fill caller-owned final and best checkpoints. */
bool benchmark_train(const Model_Ops *ops, Dataset *data, void *optimizer,
        void *final, void *best, Learning *learning);

/** @brief Compare checkpoints and benchmark warmed inference. */
bool benchmark_finish(const Condition *condition, const Model_Ops *ops,
        const Dataset *data, const void *final, const void *best,
        const Learning *learning);

#ifdef SPN_R2
/** @brief Benchmark a fixed prepared inference model using the shared protocol. */
bool benchmark_inference(Predict predict, const void *model,
        const Dataset *data, const char *backend);
#endif

#endif
