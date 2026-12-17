/** @file rrn_optimizer.c */
#include "rrn/rrn_optimizer.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"


/** @brief Apply the normalized cost of using additional recurrent steps. */
static float cost(size_t index, size_t steps, float penalty) {
    return steps == 1 ? 0.0f : penalty * (float)index / (float)(steps - 1);
}


void rrn_training_trace(const RRN_Network *network, const RRN_Router *router,
        const Dataset_Record *record, size_t steps, float penalty,
        RRN_Trace *trace) {
    const float *previous = NULL;
    float survival = 1.0f;
    trace->expected_loss = 0.0f;
    trace->objective = 0.0f;
    trace->expected_steps = 0.0f;

    for (size_t t = 0; t < steps; t++) {
        rrn_step(network, record->X, previous, trace->h[t]);
        previous = trace->h[t];
        bool terminal = t + 1 == steps;
        float q = terminal ? 1.0f : 0.0f;
        float remaining = 1.0f - q;
        float score = 0.0f;

        if (router != NULL && !terminal) {
            score = rrn_score(router, previous);

            if (!isfinite(score)) {
                trace->expected_loss = score;
                trace->objective = score;
            }

            float e = expf(-fabsf(score));
            float large = 1.0f / (1.0f + e);
            float small = e / (1.0f + e);
            q = score >= 0.0f ? large : small;
            remaining = score >= 0.0f ? small : large;
        }

        trace->score[t] = score;
        trace->stop[t] = q;
        trace->continuation[t] = remaining;
        trace->survival[t] = survival;
        float mass = survival * q;
        trace->mass[t] = mass;
        survival *= remaining;

        if (router != NULL || terminal) {
            float maximum;
            float total = nn_softmax(previous, trace->probabilities[t],
                    &maximum);
            size_t target = nn_argmax(record->Y);
            trace->loss[t] = maximum - previous[target] + logf(total);
            trace->expected_loss += mass * trace->loss[t];
            trace->objective += mass * (trace->loss[t]
                    + cost(t, steps, penalty));
            trace->expected_steps += mass * (float)(t + 1);
        }
    }
}


void rrn_accumulate(const RRN_Network *network, const RRN_Router *router,
        const Dataset_Record *record, size_t steps, float penalty,
        const RRN_Trace *trace, RRN_Network *sum, RRN_Router *router_sum) {
    float recurrence[NN_CLASSES] = {0};
    float future = 0.0f;

    for (size_t t = steps; t-- > 0;) {
        float local[NN_CLASSES];
        float route_delta = 0.0f;

        if (router != NULL) {
            float value = trace->loss[t] + cost(t, steps, penalty);

            if (t + 1 < steps) {
                route_delta = trace->survival[t] * trace->stop[t]
                        * trace->continuation[t] * (value - future);
                router_sum->b += route_delta;

                for (size_t j = 0; j < NN_CLASSES; j++) {
                    router_sum->w[j] += route_delta * trace->h[t][j];
                }
            }

            future = trace->stop[t] * value + trace->continuation[t] * future;
        }

        for (size_t j = 0; j < NN_CLASSES; j++) {
            float delta = recurrence[j];

            if (router != NULL || t + 1 == steps) {
                delta += trace->mass[t]
                        * (trace->probabilities[t][j] - record->Y[j]);
            }

            if (router != NULL) {
                delta += router->w[j] * route_delta;
            }

            local[j] = delta;
            sum->b[j] += delta;

            for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
                sum->wx[j * NN_INPUT_COUNT + i] += delta * record->X[i];
            }
        }

        if (t > 0) {
            nn_backprop(NN_CLASSES, NN_CLASSES, network->wh, trace->h[t - 1],
                    local, sum->wh, (float[NN_CLASSES]){0}, recurrence);
        }
    }
}


void rrn_optimizer_init(RRN_Optimizer *optimizer,
        RRN_RouterOptimizer *router, uint64_t seed) {
    *optimizer = (RRN_Optimizer){.first_power = 1.0f, .second_power = 1.0f};

    if (router != NULL) {
        *router = (RRN_RouterOptimizer){0};
    }

    rrn_network_init(&optimizer->model, router == NULL ? NULL : &router->model,
            seed);
}


void rrn_optimizer_update(RRN_Optimizer *optimizer,
        RRN_RouterOptimizer *router, size_t steps, size_t count, float rate) {
    NN_AdamStep step = nn_adam_step(&optimizer->first_power,
            &optimizer->second_power, count, rate);
    RRN_Network *model = &optimizer->model;
    const RRN_Network *gradient = &optimizer->gradient;
    RRN_Network *first = &optimizer->first;
    RRN_Network *second = &optimizer->second;
    nn_adam_update(NN_CLASSES * NN_INPUT_COUNT, model->wx, first->wx,
            second->wx, gradient->wx, step);
    nn_adam_update(NN_CLASSES, model->b, first->b, second->b, gradient->b,
            step);

    if (steps > 1) {
        nn_adam_update(NN_CLASSES * NN_CLASSES, model->wh, first->wh,
                second->wh, gradient->wh, step);
    }

    if (router != NULL && steps > 1) {
        nn_adam_update(NN_CLASSES, router->model.w, router->first.w,
                router->second.w, router->gradient.w, step);
        nn_adam_update(1, &router->model.b, &router->first.b, &router->second.b,
                &router->gradient.b, step);
    }
}
