/** @file ff_variant.c
 *  @brief Instantiate the unmodified reference at its declared dimensions.
 */
#include <math.h>

#include "benchmark/benchmark.h"

/* Each translation unit gets private reference symbols and exact-size types. */
#define FF_SYMBOL_INNER(name, w, d) name##_##w##_##d
#define FF_SYMBOL(name, w, d) FF_SYMBOL_INNER(name, w, d)
#define FF_LOCAL(name) FF_SYMBOL(name, NN_WIDTH, NN_DEPTH)
#define ff_network_init FF_LOCAL(ff_network_init)
#define ff_network_logits FF_LOCAL(ff_network_logits)
#define ff_network_forward FF_LOCAL(ff_network_forward)
#define ff_network_trace FF_LOCAL(ff_network_trace)
#define ff_network_observe FF_LOCAL(ff_network_observe)
#define ff_network_decode FF_LOCAL(ff_network_decode)
#define ff_optimizer_init FF_LOCAL(ff_optimizer_init)
#define ff_optimizer_backward FF_LOCAL(ff_optimizer_backward)
#define ff_optimizer_fixed FF_LOCAL(ff_optimizer_fixed)
#define ff_optimizer_update FF_LOCAL(ff_optimizer_update)

#include "ff_network.c"
#include "ff_optimizer.c"

enum { PARAMETERS = NN_STEPS * (2 * NN_WIDTH * NN_WIDTH + NN_WIDTH)
        + 8 * NN_WIDTH + NN_CLASSES };
_Static_assert(sizeof(FF_Network) == PARAMETERS * sizeof(float),
        "Reference model must contain dense float arrays without padding");


static double backward(void *optimizer, Dataset *data, size_t count) {
    return ff_optimizer_backward(optimizer, data, count);
}


static void update(void *optimizer, size_t count) {
    (void)count;
    ff_optimizer_update(optimizer, BENCH_RATE);
}


static void inspect(const void *optimizer, size_t count, Numeric *gradient,
        Numeric *state) {
    const FF_Optimizer *self = optimizer;
    float values[PARAMETERS];
    memcpy(values, &self->gradient, sizeof(values));

    for (size_t i = 0; i < PARAMETERS; i++) {
        numeric_add(gradient, values[i] / (float)count);
    }

    const FF_Network *const fields[] = {&self->model, &self->first,
        &self->second};

    for (size_t j = 0; j < sizeof(fields) / sizeof(fields[0]); j++) {
        memcpy(values, fields[j], sizeof(values));

        for (size_t i = 0; i < PARAMETERS; i++) {
            numeric_add(state, values[i]);
        }
    }
}


static void snapshot(const void *optimizer, void *model) {
    const FF_Optimizer *self = optimizer;
    *(FF_Network *)model = self->model;
}


static RRN_Result infer(const void *model, const float *x) {
    RRN_Result result = {0};
    ff_network_logits(model, x, result.logits);
    return result;
}


static double observe(const void *model, const Dataset_Record *record) {
    NN_Trace trace;
    float affine[NN_ACTIVATIONS];
    double peak = 0.0;
    ff_network_observe(model, record->X, &trace, affine);

    for (size_t i = 0; i < NN_ACTIVATIONS; i++) {
        if (!isfinite(affine[i])) {
            return affine[i];
        }

        peak = fmax(peak, fabsf(affine[i]));
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        if (!isfinite(trace.logits[i])) {
            return trace.logits[i];
        }

        peak = fmax(peak, fabsf(trace.logits[i]));
    }

    return peak;
}


/** @brief Run an exact-size FFN and release Adam before inference timing. */
bool FF_LOCAL(run_ff)(const Condition *condition, uint64_t seed,
        Dataset *data) {
    const Model_Ops ops = {
        .size = {
            .parameters = PARAMETERS,
            .model_bytes = sizeof(FF_Network),
            .gradient_bytes = sizeof(FF_Network),
            .moments_bytes = 2 * sizeof(FF_Network),
            .control_bytes = sizeof(FF_Optimizer) - 4 * sizeof(FF_Network),
            .trace_bytes = sizeof(NN_Trace),
            .backward_bytes = (NN_CLASSES + 2 * NN_WIDTH
                    + (NN_DEPTH > 0 ? NN_WIDTH : 0)) * sizeof(float),
            .inference_bytes = (NN_WIDTH * (NN_DEPTH > 0 ? 3 : 1))
                    * sizeof(float)
        },
        .backward = backward, .update = update, .inspect = inspect,
        .snapshot = snapshot, .infer = infer, .observe = observe
    };
    FF_Network final;
    FF_Network best;
    Learning learning;

    {
        FF_Optimizer optimizer;
        ff_optimizer_init(&optimizer, seed);

        if (!benchmark_train(condition, &ops, data, &optimizer, &final, &best,
                &learning)) {
            return false;
        }
    }

    return benchmark_finish(condition, &ops, data, &final, &best, &learning);
}
