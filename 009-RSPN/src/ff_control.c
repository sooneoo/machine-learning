/** @file ff_control.c @brief Compact tanh reference on selected terminals. */
#include <string.h>

#include "benchmark/models.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"

typedef struct {
    size_t d, width, heads, count, input_bias, decoder, output_bias;
    uint8_t features[NN_INPUT_COUNT];
} Layout;

typedef struct {
    const Layout *layout;
    float *p;
} Model;

typedef struct {
    Model model;
    float *gradient, *first, *second;
    float first_power, second_power;
} Training;


/** @brief Hidden tanh and logits with three logical outputs. */
static void forward(const Model *model, const float *x, float *input,
        float *hidden, float *affine, float *logits) {
    const Layout *l = model->layout;
    const float *p = model->p;

    for (size_t i = 0; i < l->d; i++) {
        input[i] = x[l->features[i]];
    }

    nn_affine(l->width, l->d, p, p + l->input_bias, input, affine);

    for (size_t j = 0; j < l->width; j++) {
        hidden[j] = tanhf(affine[j]);
    }

    nn_affine(l->heads, l->width, p + l->decoder, p + l->output_bias, hidden,
            logits);

    if (l->heads == 2) {
        logits[2] = 0.0f;
    }
}


static void infer(const void *context, const float *x, float *logits) {
    const Model *model = context;
    float input[NN_INPUT_COUNT], hidden[3], affine[3];
    forward(model, x, input, hidden, affine, logits);
}


static double observe(const void *context, const Dataset_Record *record) {
    const Model *model = context;
    float input[NN_INPUT_COUNT], hidden[3], affine[3], logits[NN_CLASSES];
    forward(model, record->X, input, hidden, affine, logits);
    double peak = 0;

    for (size_t j = 0; j < model->layout->width; j++) {
        if (!isfinite(affine[j])) {
            return affine[j];
        }

        peak = fmax(peak, fabsf(affine[j]));
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        if (!isfinite(logits[j])) {
            return logits[j];
        }

        peak = fmax(peak, fabsf(logits[j]));
    }

    return peak;
}


static double backward(void *context, Dataset *data, size_t count) {
    Training *self = context;
    const Layout *l = self->model.layout;
    const float *p = self->model.p;
    float *sum = self->gradient;
    memset(sum, 0, l->count * sizeof(float));
    double loss = 0.0;

    for (size_t i = 0; i < count; i++) {
        const Dataset_Record *record = dataset_record(data);
        float input[NN_INPUT_COUNT], hidden[3], affine[3], logits[NN_CLASSES];
        float delta[NN_CLASSES], dh[3];
        forward(&self->model, record->X, input, hidden, affine, logits);
        loss += nn_loss(logits, record->Y, delta);
        nn_backprop(l->heads, l->width, p + l->decoder, hidden, delta,
                sum + l->decoder, sum + l->output_bias, dh);

        for (size_t j = 0; j < l->width; j++) {
            float g = dh[j] * (1.0f - hidden[j] * hidden[j]);
            sum[l->input_bias + j] += g;

            for (size_t k = 0; k < l->d; k++) {
                sum[l->d * j + k] += g * input[k];
            }
        }
    }

    return loss / (double)count;
}


static void update(void *context, size_t count) {
    Training *self = context;
    NN_AdamStep step = nn_adam_step(&self->first_power, &self->second_power,
            count, BENCH_RATE);
    nn_adam_update(self->model.layout->count, self->model.p, self->first,
            self->second, self->gradient, step);
}


static void inspect(const void *context, size_t count, Numeric *gradient,
        Numeric *state) {
    const Training *self = context;

    for (size_t i = 0; i < self->model.layout->count; i++) {
        numeric_add(gradient, self->gradient[i] / (float)count);
        numeric_add(state, self->model.p[i]);
        numeric_add(state, self->first[i]);
        numeric_add(state, self->second[i]);
    }
}


static void snapshot(const void *context, void *target) {
    const Training *self = context;
    Model *model = target;
    memcpy(model->p, self->model.p, model->layout->count * sizeof(float));
}


bool run_small_ff(const Condition *condition, unsigned int mask, size_t width,
        size_t heads, uint64_t seed, Dataset *data) {
    Layout l = {.width = width, .heads = heads};

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        if ((mask & (1u << i)) != 0) {
            l.features[l.d++] = (uint8_t)i;
        }
    }

    l.input_bias = l.d * width;
    l.decoder = l.input_bias + width;
    l.output_bias = l.decoder + heads * width;
    l.count = l.output_bias + heads;
    size_t bytes = l.count * sizeof(float);
    const Model_Ops ops = {
        .size = {
            .parameters = l.count, .model_bytes = bytes,
            .gradient_bytes = bytes, .moments_bytes = 2 * bytes,
            .control_bytes = 2 * sizeof(float),
            .trace_bytes = (NN_INPUT_COUNT + 6 + NN_CLASSES) * sizeof(float),
            .backward_bytes = (3 + NN_CLASSES) * sizeof(float),
            .inference_bytes = (NN_INPUT_COUNT + 6) * sizeof(float)
        },
        .backward = backward, .update = update, .inspect = inspect,
        .snapshot = snapshot, .infer = infer, .observe = observe
    };
    printf("reference_layout,%zu\n", sizeof(l));
    float final_p[l.count], best_p[l.count];
    Model final = {&l, final_p};
    Model best = {&l, best_p};
    Learning learning;

    {
        float p[l.count], gradient[l.count], first[l.count], second[l.count];
        memset(p, 0, bytes);
        memset(first, 0, bytes);
        memset(second, 0, bytes);
        nn_glorot(p, width, l.d, &seed);
        nn_glorot(p + l.decoder, heads, width, &seed);
        Training training = {
            .model = {&l, p}, .gradient = gradient, .first = first,
            .second = second, .first_power = 1, .second_power = 1
        };

        if (!benchmark_train(&ops, data, &training, &final, &best, &learning)) {
            return false;
        }
    }

    return benchmark_finish(condition, &ops, data, &final, &best, &learning);
}
