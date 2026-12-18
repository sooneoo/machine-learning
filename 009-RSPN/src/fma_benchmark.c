/** @file fma_benchmark.c */
#include <math.h>
#include <string.h>

#include "benchmark/models.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"

typedef struct {
    const Fma_Candidate *candidate;
    const Fma_Plan *plan;
    float *p;
} Model;

typedef struct {
    Model model;
    float *gradient, *first, *second;
    float first_power, second_power;
} Training;


static void infer(const void *context, const float *x, float *logits) {
    const Model *model = context;
    fma_logits(&model->candidate->graph, model->plan, x, model->p, logits);
}


static void direct(const void *context, const float *x, float *logits) {
    const Model *model = context;
    model->candidate->direct(x, model->p, logits);
}


static void snapshot(const void *context, void *target) {
    const Training *training = context;
    Model *model = target;
    memcpy(model->p, training->model.p,
            model->candidate->graph.param_count * sizeof(float));
}


static double backward(void *context, Dataset *data, size_t count) {
    Training *training = context;
    const Model *model = &training->model;
    const Fma_Graph *g = &model->candidate->graph;
    double sum = 0.0;
    memset(training->gradient, 0, g->param_count * sizeof(float));

    for (size_t i = 0; i < count; i++) {
        const Dataset_Record *record = dataset_record(data);
        float values[g->node_count];
        float logits[NN_CLASSES];
        float delta[NN_CLASSES];
        fma_trace(g, model->plan, record->X, model->p, values, logits);
        sum += nn_loss(logits, record->Y, delta);
        fma_backward(g, model->plan, record->X, model->p, values, delta,
                training->gradient, NULL);
    }

    return sum / (double)count;
}


static void update(void *context, size_t count) {
    Training *training = context;
    NN_AdamStep step = nn_adam_step(&training->first_power,
            &training->second_power, count, BENCH_RATE);
    nn_adam_update(training->model.candidate->graph.param_count,
            training->model.p, training->first, training->second,
            training->gradient, step);
}


static void inspect(const void *context, size_t count, Numeric *gradient,
        Numeric *state) {
    const Training *training = context;
    size_t n = training->model.candidate->graph.param_count;

    for (size_t i = 0; i < n; i++) {
        numeric_add(gradient, training->gradient[i] / (float)count);
        numeric_add(state, training->model.p[i]);
        numeric_add(state, training->first[i]);
        numeric_add(state, training->second[i]);
    }
}


static double observe(const void *context, const Dataset_Record *record) {
    const Model *model = context;
    const Fma_Graph *g = &model->candidate->graph;
    float values[g->node_count];
    float logits[NN_CLASSES];
    double peak = 0.0;
    fma_trace(g, model->plan, record->X, model->p, values, logits);

    for (size_t i = 0; i < g->node_count; i++) {
        if (!isfinite(values[i])) {
            return values[i];
        }

        peak = fmax(peak, fabsf(values[i]));
    }

    return peak;
}


/** @brief Check input sensitivity of both independent class contrasts. */
static void sensitivity(const Model *model, const Dataset *data) {
    const Fma_Graph *g = &model->candidate->graph;
    double peak[NN_INPUT_COUNT] = {0};

    for (size_t i = 0; i < IRIS_VALIDATION_COUNT; i++) {
        const float *x = data->records[IRIS_TRAIN_COUNT + i].X;
        float logits[NN_CLASSES];
        float values[g->node_count];
        fma_trace(g, model->plan, x, model->p, values, logits);

        for (size_t j = 0; j + 1 < NN_CLASSES; j++) {
            float dx[NN_INPUT_COUNT] = {0};
            float delta[NN_CLASSES] = {0};
            delta[j] = 1.0f;
            delta[NN_CLASSES - 1] = -1.0f;
            fma_backward(g, model->plan, x, model->p, values, delta, NULL, dx);

            for (size_t k = 0; k < NN_INPUT_COUNT; k++) {
                peak[k] = fmax(peak[k], fabsf(dx[k]));
            }
        }
    }

    printf("sensitivity,%.9g,%.9g,%.9g,%.9g\n", peak[0], peak[1], peak[2],
            peak[3]);
}


bool run_graph(const Condition *condition, const Fma_Candidate *candidate,
        uint64_t seed, Dataset *data) {
    const Fma_Graph *g = &candidate->graph;
    uint8_t order[g->node_count];
    uint8_t slots[g->node_count];
    Fma_Plan plan = {.order = order, .slot = slots};

    if (!fma_prepare(g, &plan) || plan.features != candidate->mask) {
        puts("failure,0,0,invalid_graph");
        return false;
    }

    size_t bytes = g->param_count * sizeof(float);
    size_t nodes = g->node_count;
    size_t topology = sizeof(*g) + nodes * sizeof(Fma_Node);
    size_t schedule = sizeof(plan) + sizeof(order) + sizeof(slots);
    printf("graph,%zu,%zu,%zu,%zu,%u,%zu,%zu,%zu,%zu,%zu,%u\n",
            nodes, nodes * 3 + NN_CLASSES, plan.depth, plan.slots,
            g->const_count, plan.parameter_uses, plan.constant_uses, topology,
            schedule, sizeof(float) * g->const_count, plan.features);
    const Model_Ops ops = {
        .size = {
            .parameters = g->param_count, .model_bytes = bytes,
            .gradient_bytes = bytes, .moments_bytes = 2 * bytes,
            .control_bytes = 2 * sizeof(float),
            .trace_bytes = nodes * sizeof(float),
            .backward_bytes = (nodes + 2 * NN_CLASSES) * sizeof(float),
            .inference_bytes = plan.slots * sizeof(float)
        },
        .backward = backward, .update = update, .inspect = inspect,
        .snapshot = snapshot, .infer = infer, .direct = direct,
        .observe = observe
    };
    float final_p[g->param_count];
    float best_p[g->param_count];
    Model final = {candidate, &plan, final_p};
    Model best = {candidate, &plan, best_p};
    Learning learning;

    {
        float p[g->param_count];
        float gradient[g->param_count];
        float first[g->param_count];
        float second[g->param_count];
        memset(first, 0, bytes);
        memset(second, 0, bytes);
        fma_initialize(g, p, seed);
        Training training = {
            .model = {candidate, &plan, p}, .gradient = gradient,
            .first = first, .second = second, .first_power = 1,
            .second_power = 1
        };

        if (!benchmark_train(&ops, data, &training, &final, &best, &learning)) {
            return false;
        }
    }

    sensitivity(&final, data);
    return benchmark_finish(condition, &ops, data, &final, &best, &learning);
}
