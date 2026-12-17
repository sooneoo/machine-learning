/** @file budget_benchmark.c */
#include <inttypes.h>
#include <math.h>
#include <string.h>

#include "benchmark/budget_plan.h"
#include "nn/detail/adam.h"

enum { STEPS = 4, ALL_FEATURES = (1 << NN_INPUT_COUNT) - 1 };

typedef struct {
    const Budget_Layout *layout;
    float *parameters;
} Model;

typedef struct {
    Model model;
    float *gradient;
    float *first;
    float *second;
    float first_power;
    float second_power;
} Training;

static const char *const profile_names[] = {
    "dense3", "cycle3", "diagonal3", "dense2", "diagonal2", "tied2", "fixed2",
    "upper2", "lower2"
};


void budget_list(void) {
    puts("profile_id,feature_mask,mode,seed,profile,states,inputs,"
            "parameters,recurrent_parameters,recurrent_edges");

    for (uint64_t seed = 42; seed <= 46; seed++) {
        for (size_t i = 0; i < BUDGET_PROFILES; i++) {
            size_t profile = seed % 2 == 0 ? i : BUDGET_PROFILES - 1 - i;
            unsigned int first = profile == BUDGET_FIXED2 ? 1 : ALL_FEATURES;

            for (unsigned int features = first; features <= ALL_FEATURES;
                    features++) {
                for (size_t mode = 0; mode < 2; mode++) {
                    bool adaptive = (mode + seed) % 2 == 0;
                    Budget_Layout layout = budget_layout(
                            (Budget_Profile)profile, features, adaptive);
                    printf("%zu,%u,%s,%" PRIu64 ",%s,%zu,%zu,%zu,%zu,%zu\n",
                            profile, features, adaptive ? "adaptive" : "fixed",
                            seed, profile_names[profile], layout.states,
                            layout.input_count, layout.parameters,
                            layout.recurrent_parameters, layout.edge_count);
                }
            }
        }
    }
}


static double backward(void *context, Dataset *data, size_t count) {
    Training *training = context;
    const Model *model = &training->model;
    double sum = 0.0;
    memset(training->gradient, 0,
            model->layout->parameters * sizeof(*training->gradient));

    for (size_t i = 0; i < count; i++) {
        const Dataset_Record *record = dataset_record(data);
        RRN_Trace trace;
        budget_trace(model->layout, model->parameters, record, STEPS, &trace);
        budget_gradient(model->layout, model->parameters, record, STEPS, &trace,
                training->gradient);
        sum += trace.expected_loss;
    }

    return sum / (double)count;
}


static void update(void *context, size_t count) {
    Training *training = context;
    NN_AdamStep step = nn_adam_step(&training->first_power,
            &training->second_power, count, BENCH_RATE);
    nn_adam_update(training->model.layout->parameters,
            training->model.parameters, training->first, training->second,
            training->gradient, step);
}


static void inspect(const void *context, size_t count, Numeric *gradient,
        Numeric *state) {
    const Training *training = context;

    for (size_t i = 0; i < training->model.layout->parameters; i++) {
        numeric_add(gradient, training->gradient[i] / (float)count);
        numeric_add(state, training->model.parameters[i]);
        numeric_add(state, training->first[i]);
        numeric_add(state, training->second[i]);
    }
}


static void snapshot(const void *context, void *target) {
    const Training *training = context;
    Model *model = target;
    memcpy(model->parameters, training->model.parameters,
            model->layout->parameters * sizeof(*model->parameters));
}


static RRN_Result infer(const void *context, const float *input) {
    const Model *model = context;
    return budget_infer(model->layout, model->parameters, input, STEPS);
}


static void soft(const void *context, const Dataset_Record *record,
        RRN_Trace *trace) {
    const Model *model = context;
    budget_trace(model->layout, model->parameters, record, STEPS, trace);
}


static double observe(const void *context, const Dataset_Record *record) {
    RRN_Trace trace;
    soft(context, record, &trace);
    double maximum = 0.0;

    for (size_t t = 0; t < STEPS; t++) {
        if (!isfinite(trace.score[t])) {
            return trace.score[t];
        }

        maximum = fmax(maximum, fabsf(trace.score[t]));

        for (size_t j = 0; j < NN_CLASSES; j++) {
            if (!isfinite(trace.h[t][j])) {
                return trace.h[t][j];
            }

            maximum = fmax(maximum, fabsf(trace.h[t][j]));
        }
    }

    return maximum;
}


bool run_budget(Budget_Profile profile, unsigned int features, bool adaptive,
        bool held_out, uint64_t seed, Dataset *data) {
    Budget_Layout layout = budget_layout(profile, features, adaptive);
    size_t count = layout.parameters;
    size_t bytes = count * sizeof(float);
    const Condition condition = {
        .name = adaptive ? "rrn-adaptive" : "rrn-fixed-k",
        .adaptive = adaptive, .steps = STEPS, .validation_only = !held_out
    };
    const Model_Ops ops = {
        .size = {
            .parameters = count, .model_bytes = bytes, .gradient_bytes = bytes,
            .moments_bytes = 2 * bytes, .control_bytes = 2 * sizeof(float),
            .trace_bytes = sizeof(RRN_Trace),
            .backward_bytes = (2 * NN_CLASSES + 1) * sizeof(float),
            .inference_bytes = 2 * NN_CLASSES * sizeof(float)
        },
        .backward = backward, .update = update, .inspect = inspect,
        .snapshot = snapshot, .infer = infer, .soft = soft, .observe = observe
    };
    float final_parameters[count];
    float best_parameters[count];
    Model final = {&layout, final_parameters};
    Model best = {&layout, best_parameters};
    Learning learning;

    {
        float parameters[count];
        float gradient[count];
        float first[count];
        float second[count];
        memset(first, 0, bytes);
        memset(second, 0, bytes);
        budget_init(&layout, parameters, seed);
        Training training = {
            .model = {&layout, parameters}, .gradient = gradient,
            .first = first, .second = second, .first_power = 1.0f,
            .second_power = 1.0f
        };

        if (!benchmark_train(&condition, &ops, data, &training, &final, &best,
                &learning)) {
            return false;
        }
    }

    printf("layout_bytes,%zu\n", sizeof(layout));
    return benchmark_finish(&condition, &ops, data, &final, &best, &learning);
}
