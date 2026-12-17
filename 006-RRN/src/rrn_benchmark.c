/** @file rrn_benchmark.c
 *  @brief Connect the common benchmark to fixed and adaptive RRN variants.
 */
#include <math.h>

#include "benchmark/benchmark.h"

/** @brief Borrowed classifier and router with caller-managed lifetimes. */
typedef struct {
    const RRN_Network *network;
    const RRN_Router *router;
    size_t steps;
    float penalty;
} View;

typedef struct {
    View view;
    RRN_Optimizer *optimizer;
    RRN_RouterOptimizer *router;
} Training;


/** @brief Emit a trace without changing model parameters. */
static void soft(const void *context, const Dataset_Record *record,
        RRN_Trace *trace) {
    const View *view = context;
    rrn_training_trace(view->network, view->router, record, view->steps,
            view->penalty, trace);
}


static double backward(void *context, Dataset *data, size_t count) {
    Training *training = context;
    RRN_Optimizer *optimizer = training->optimizer;
    RRN_RouterOptimizer *router = training->router;
    RRN_Router *router_sum = router == NULL ? NULL : &router->gradient;
    double sum = 0.0;
    optimizer->gradient = (RRN_Network){0};

    if (router_sum != NULL) {
        *router_sum = (RRN_Router){0};
    }

    for (size_t i = 0; i < count; i++) {
        const Dataset_Record *record = dataset_record(data);
        RRN_Trace trace;
        soft(&training->view, record, &trace);
        rrn_accumulate(training->view.network, training->view.router, record,
                training->view.steps, training->view.penalty, &trace,
                &optimizer->gradient, router_sum);
        sum += trace.expected_loss;
    }

    return sum / (double)count;
}


static void update(void *context, size_t count) {
    Training *training = context;
    rrn_optimizer_update(training->optimizer, training->router,
            training->view.steps, count, BENCH_RATE);
}


static void inspect_network(const RRN_Network *network, float divisor,
        Numeric *stats) {
    for (size_t i = 0; i < NN_CLASSES * NN_INPUT_COUNT; i++) {
        numeric_add(stats, network->wx[i] / divisor);
    }

    for (size_t i = 0; i < NN_CLASSES * NN_CLASSES; i++) {
        numeric_add(stats, network->wh[i] / divisor);
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        numeric_add(stats, network->b[i] / divisor);
    }
}


static void inspect_router(const RRN_Router *router, float divisor,
        Numeric *stats) {
    for (size_t i = 0; i < NN_CLASSES; i++) {
        numeric_add(stats, router->w[i] / divisor);
    }

    numeric_add(stats, router->b / divisor);
}


static void inspect(const void *context, size_t count, Numeric *gradient,
        Numeric *state) {
    const Training *training = context;
    const RRN_Optimizer *optimizer = training->optimizer;
    const RRN_RouterOptimizer *router = training->router;
    inspect_network(&optimizer->gradient, (float)count, gradient);
    inspect_network(&optimizer->model, 1.0f, state);
    inspect_network(&optimizer->first, 1.0f, state);
    inspect_network(&optimizer->second, 1.0f, state);

    if (router != NULL) {
        inspect_router(&router->gradient, (float)count, gradient);
        inspect_router(&router->model, 1.0f, state);
        inspect_router(&router->first, 1.0f, state);
        inspect_router(&router->second, 1.0f, state);
    }
}


static void snapshot(const void *context, void *destination) {
    const Training *training = context;
    const View *out = destination;
    *(RRN_Network *)out->network = *training->view.network;

    if (out->router != NULL) {
        *(RRN_Router *)out->router = *training->view.router;
    }
}


static RRN_Result infer(const void *context, const float *x) {
    const View *view = context;
    return rrn_infer(view->network, view->router, x, view->steps);
}


static double observe(const void *context, const Dataset_Record *record) {
    const View *view = context;
    const float *previous = NULL;
    float state[2][NN_CLASSES];
    double peak = 0.0;

    for (size_t t = 0; t < view->steps; t++) {
        float *current = state[t % 2];
        rrn_step(view->network, record->X, previous, current);
        previous = current;

        for (size_t j = 0; j < NN_CLASSES; j++) {
            if (!isfinite(current[j])) {
                return current[j];
            }

            peak = fmax(peak, fabsf(current[j]));
        }

        if (view->router != NULL && t + 1 < view->steps) {
            float score = rrn_score(view->router, current);

            if (!isfinite(score)) {
                return score;
            }

            peak = fmax(peak, fabsf(score));
        }
    }

    return peak;
}


static bool run(const Condition *condition, uint64_t seed, Dataset *data,
        RRN_Router *final_router, RRN_Router *best_router) {
    size_t router_bytes = condition->adaptive ? sizeof(RRN_Router) : 0;
    size_t parameter_bytes = sizeof(RRN_Network) + router_bytes;
    const Model_Ops ops = {
        .size = {
            .parameters = RRN_AFFINE_PARAMETERS
                    + (condition->adaptive ? RRN_ROUTER_PARAMETERS : 0),
            .model_bytes = parameter_bytes,
            .gradient_bytes = parameter_bytes,
            .moments_bytes = 2 * parameter_bytes,
            .control_bytes = sizeof(RRN_Optimizer) - 4 * sizeof(RRN_Network),
            .trace_bytes = sizeof(RRN_Trace),
            .backward_bytes = (3 * NN_CLASSES + 1) * sizeof(float),
            .inference_bytes = 2 * NN_CLASSES * sizeof(float)
        },
        .backward = backward, .update = update, .inspect = inspect,
        .snapshot = snapshot, .infer = infer, .soft = soft, .observe = observe
    };
    RRN_Network final_network;
    RRN_Network best_network;
    View final = {&final_network, final_router, condition->steps,
        condition->penalty};
    View best = {&best_network, best_router, condition->steps,
        condition->penalty};
    Learning learning;

    {
        RRN_Optimizer optimizer;
        RRN_RouterOptimizer adaptive;
        RRN_RouterOptimizer *router = condition->adaptive ? &adaptive : NULL;
        rrn_optimizer_init(&optimizer, router, seed);
        Training training = {
            .view = {&optimizer.model, router == NULL ? NULL : &router->model,
                condition->steps, condition->penalty},
            .optimizer = &optimizer, .router = router
        };

        if (!benchmark_train(condition, &ops, data, &training, &final, &best,
                &learning)) {
            return false;
        }
    }

    return benchmark_finish(condition, &ops, data, &final, &best, &learning);
}


bool run_rrn(const Condition *condition, uint64_t seed, Dataset *data) {
    if (condition->adaptive) {
        RRN_Router final;
        RRN_Router best;
        return run(condition, seed, data, &final, &best);
    }

    return run(condition, seed, data, NULL, NULL);
}
