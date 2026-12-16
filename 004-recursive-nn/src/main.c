/** @file main.c
 *  @brief Fixed-budget training, comparison measurements and trace capture.
 */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ff/ff_optimizer.h"
#include "hal/hal.h"
#include "nn/detail/dense.h"
#include "recursive/r_optimizer.h"

enum {
    EPOCHS = 100,
    EPOCH_RECORDS = 4096,
    BATCH = 64,
    VALIDATION_RECORDS = 4096,
    BENCH_INPUTS = 128,
    BENCH_PASSES = 24,
    BENCH_REPEATS = 7,
    TRACE_EXAMPLES_PER_HOP = 4
};
static const uint64_t model_seed = UINT64_C(42);
static const uint64_t training_seed = UINT64_C(0xa6c172e34b592d08);
static const uint64_t validation_seed = UINT64_C(0xcd59b7248a10f63e);
static const float learning_rate = 0.001f;

_Static_assert(EPOCH_RECORDS % BATCH == 0, "Epoch must end at batch boundary");
_Static_assert(BENCH_REPEATS % 2 == 1, "Use an odd number of timing repeats");

typedef enum { FORWARD, RECURSIVE } Variant;

typedef struct {
    Variant variant;
    union {
        FF_Optimizer forward;
        R_Optimizer recursive;
    } training;
} Experiment;

typedef struct {
    double loss;
    double seconds;
} EpochResult;

typedef struct {
    double loss;
    double accuracy;
} Evaluation;

typedef struct {
    double loss[NN_MAX_HOPS][NN_STEPS + 1];
    size_t correct[NN_MAX_HOPS][NN_STEPS + 1];
    size_t saturated[NN_MAX_HOPS][NN_STEPS + 1];
    size_t predictions[NN_NODES];
    size_t count[NN_MAX_HOPS];
} Diagnostic;

/** @brief Train one variant and record epoch losses and elapsed time. */
static bool measure_learning(Experiment *experiment,
        EpochResult epochs[EPOCHS]) {
    Dataset dataset = {.rng_state = training_seed};
    double start;

    if (!hal_clock(&start)) {
        return false;
    }

    for (size_t epoch = 0; epoch < EPOCHS; epoch++) {
        double loss = 0.0;

        for (size_t offset = 0; offset < EPOCH_RECORDS; offset += BATCH) {
            double batch_loss;

            if (experiment->variant == FORWARD) {
                FF_Optimizer *optimizer = &experiment->training.forward;
                batch_loss = ff_optimizer_backward(optimizer, &dataset, BATCH);

                if (!isfinite(batch_loss)) {
                    return false;
                }

                ff_optimizer_update(optimizer, learning_rate);
            } else {
                R_Optimizer *optimizer = &experiment->training.recursive;
                batch_loss = r_optimizer_backward(optimizer, &dataset, BATCH);

                if (!isfinite(batch_loss)) {
                    return false;
                }

                r_optimizer_update(optimizer, learning_rate);
            }

            loss += batch_loss;
        }

        double end;

        if (!hal_clock(&end)) {
            return false;
        }

        epochs[epoch] = (EpochResult){
            .loss = loss / (EPOCH_RECORDS / BATCH), .seconds = end - start
        };
    }

    return true;
}


/** @brief Read the memory high-water mark before evaluation. */
static bool measure_training_memory(double *mebibytes) {
    return hal_peak_resident(mebibytes);
}


/** @brief Count scalar weights and biases using the declared array sizes. */
static size_t measure_parameters(const Experiment *experiment) {
#define ARRAY_COUNT(member) (sizeof(member) / sizeof((member)[0]))
    if (experiment->variant == FORWARD) {
        const FF_Network *ff = &experiment->training.forward.model;
        return ARRAY_COUNT(ff->encoder_weights) + ARRAY_COUNT(ff->encoder_bias)
                + NN_STEPS * (ARRAY_COUNT(ff->hidden_weights[0])
                + ARRAY_COUNT(ff->hidden_bias[0]))
                + ARRAY_COUNT(ff->decoder_weights)
                + ARRAY_COUNT(ff->decoder_bias);
    }

    const R_Network *r = &experiment->training.recursive.model;
    return ARRAY_COUNT(r->encoder_weights) + ARRAY_COUNT(r->encoder_bias)
            + ARRAY_COUNT(r->hidden_weights) + ARRAY_COUNT(r->hidden_bias)
            + ARRAY_COUNT(r->decoder_weights) + ARRAY_COUNT(r->decoder_bias);
#undef ARRAY_COUNT
}


/** @brief Evaluate a replayable data stream with fixed, trained parameters. */
static Evaluation evaluate(const Experiment *experiment, uint64_t seed,
        size_t count) {
    Dataset dataset = {.rng_state = seed};
    double loss = 0.0;
    size_t correct = 0;

    for (size_t i = 0; i < count; i++) {
        float logits[NN_NODES];
        float delta[NN_NODES];
        const Dataset_Record *record = dataset_record(&dataset);

        if (experiment->variant == FORWARD) {
            ff_network_logits(&experiment->training.forward.model, record->X,
                    logits);
        } else {
            r_network_logits(&experiment->training.recursive.model, record->X,
                    logits);
        }

        loss += nn_loss(logits, record->Y, delta);
        correct += nn_argmax(logits) == nn_argmax(record->Y);
    }

    return (Evaluation){
        .loss = loss / (double)count,
        .accuracy = (double)correct / (double)count
    };
}


/** @brief Replay the exact stream previously consumed during training. */
static Evaluation measure_training_loss(const Experiment *experiment) {
    return evaluate(experiment, training_seed, EPOCHS * EPOCH_RECORDS);
}


/** @brief Evaluate the fixed validation stream with the final parameters. */
static Evaluation measure_validation_loss(const Experiment *experiment) {
    return evaluate(experiment, validation_seed, VALIDATION_RECORDS);
}


/** @brief Time warmed, single-sample inference on pre-encoded inputs. */
static bool measure_inference(const Experiment *experiment,
        double *microseconds) {
    float inputs[BENCH_INPUTS][NN_INPUT_COUNT];
    double samples[BENCH_REPEATS];
    Dataset dataset = {.rng_state = validation_seed};
    double checksum = 0.0;

    for (size_t i = 0; i < BENCH_INPUTS; i++) {
        const Dataset_Record *record = dataset_record(&dataset);
        memcpy(inputs[i], record->X, sizeof(inputs[i]));
    }

    /* The first repeat is warm-up. Variant selection stays outside the loop. */
    for (size_t repeat = 0; repeat <= BENCH_REPEATS; repeat++) {
        double start;

        if (!hal_clock(&start)) {
            return false;
        }

        if (experiment->variant == FORWARD) {
            const FF_Network *network = &experiment->training.forward.model;

            for (size_t pass = 0; pass < BENCH_PASSES; pass++) {
                for (size_t i = 0; i < BENCH_INPUTS; i++) {
                    float probabilities[NN_NODES];
                    ff_network_forward(network, inputs[i], probabilities);
                    checksum += probabilities[(i + pass) % NN_NODES];
                }
            }
        } else {
            const R_Network *network = &experiment->training.recursive.model;

            for (size_t pass = 0; pass < BENCH_PASSES; pass++) {
                for (size_t i = 0; i < BENCH_INPUTS; i++) {
                    float probabilities[NN_NODES];
                    r_network_forward(network, inputs[i], probabilities);
                    checksum += probabilities[(i + pass) % NN_NODES];
                }
            }
        }

        double end;

        if (!hal_clock(&end)) {
            return false;
        }

        if (repeat > 0) {
            samples[repeat - 1] = (end - start) * 1e6
                    / (BENCH_PASSES * BENCH_INPUTS);
        }
    }

    /* Observe the outputs and then select the median without a timed sort. */
    if (!isfinite(checksum) || checksum <= 0.0) {
        return false;
    }

    for (size_t i = 1; i < BENCH_REPEATS; i++) {
        double value = samples[i];
        size_t j = i;

        while (j > 0 && samples[j - 1] > value) {
            samples[j] = samples[j - 1];
            j--;
        }

        samples[j] = value;
    }

    *microseconds = samples[BENCH_REPEATS / 2];
    return true;
}


/** @brief Write one trace row, including reference path and raw activations. */
static void write_trace_row(FILE *file, size_t index, size_t hops,
        size_t step, const Dataset_Record *record, const NN_Trace *trace,
        const float logits[NN_NODES], const float probabilities[NN_NODES],
        float loss) {
    size_t start = nn_argmax(record->X + NN_NODES * NN_NODES);
    size_t node = start;
    fprintf(file, "%zu,%zu,%zu,%zu,%zu,%.9g,", index, hops, step, start,
            nn_argmax(record->Y), loss);

    for (size_t i = 0; i < NN_NODES; i++) {
        fprintf(file, "%s%zu", i == 0 ? "" : " ",
                nn_argmax(record->X + i * NN_NODES));
    }

    fprintf(file, ",%zu", start);

    for (size_t i = 0; i < hops; i++) {
        node = nn_argmax(record->X + node * NN_NODES);
        fprintf(file, " %zu", node);
    }

    for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
        fprintf(file, "%c%.9g", i == 0 ? ',' : ' ', trace->state[step][i]);
    }

    for (size_t i = 0; i < NN_NODES; i++) {
        fprintf(file, "%c%.9g", i == 0 ? ',' : ' ', logits[i]);
    }

    for (size_t i = 0; i < NN_NODES; i++) {
        fprintf(file, "%c%.9g", i == 0 ? ',' : ' ', probabilities[i]);
    }

    fputc('\n', file);
}


/** @brief Analyze intermediate decodes using frozen weights and validation. */
static bool analyze_inference(const Experiment *experiment, FILE *trace_file) {
    Dataset dataset = {.rng_state = validation_seed};
    Diagnostic summary = {0};

    if (trace_file != NULL) {
        fputs("sample,hops,step,start,target,loss,successors,path,state,"
                "logits,probabilities\n", trace_file);
    }

    for (size_t i = 0; i < VALIDATION_RECORDS; i++) {
        NN_Trace trace;
        const Dataset_Record *record = dataset_record(&dataset);
        size_t hops = (size_t)(record->X[NN_INPUT_COUNT - 1] * NN_MAX_HOPS);
        size_t group = hops - 1;

        if (experiment->variant == FORWARD) {
            ff_network_trace(&experiment->training.forward.model, record->X,
                    &trace);
        } else {
            r_network_trace(&experiment->training.recursive.model, record->X,
                    &trace);
        }

        for (size_t step = 0; step <= NN_STEPS; step++) {
            float logits[NN_NODES];
            float probabilities[NN_NODES];
            float maximum;

            if (step == NN_STEPS) {
                memcpy(logits, trace.logits, sizeof(logits));
            } else if (experiment->variant == FORWARD) {
                ff_network_decode(&experiment->training.forward.model,
                        trace.state[step], logits);
            } else {
                r_network_decode(&experiment->training.recursive.model,
                        trace.state[step], logits);
            }

            float sum = nn_softmax(logits, probabilities, &maximum);
            size_t target = nn_argmax(record->Y);
            float loss = (maximum - logits[target]) + logf(sum);

            if (!isfinite(loss)) {
                return false;
            }

            summary.loss[group][step] += loss;
            size_t prediction = nn_argmax(logits);
            summary.correct[group][step] += prediction == target;

            for (size_t j = 0; j < NN_HIDDEN_COUNT; j++) {
                summary.saturated[group][step] +=
                        fabsf(trace.state[step][j]) >= 0.99f;
            }

            if (step == NN_STEPS) {
                summary.predictions[prediction]++;
            }

            if (trace_file != NULL
                    && summary.count[group] < TRACE_EXAMPLES_PER_HOP) {
                write_trace_row(trace_file, i, hops, step, record, &trace,
                        logits, probabilities, loss);
            }
        }

        summary.count[group]++;
    }

    puts("decode,hops,step,samples,loss,accuracy,saturated_fraction");

    for (size_t group = 0; group < NN_MAX_HOPS; group++) {
        const double count = (double)summary.count[group];

        if (count > 0) {
            for (size_t step = 0; step <= NN_STEPS; step++) {
                printf("decode,%zu,%zu,%zu,%.9f,%.9f,%.9f\n", group + 1, step,
                        summary.count[group], summary.loss[group][step] / count,
                        (double)summary.correct[group][step] / count,
                        (double)summary.saturated[group][step]
                                / (count * NN_HIDDEN_COUNT));
            }
        }
    }

    puts("predicted_node,node,count");

    for (size_t node = 0; node < NN_NODES; node++) {
        printf("predicted_node,%zu,%zu\n", node, summary.predictions[node]);
    }

    return trace_file == NULL || !ferror(trace_file);
}


/** @brief Run the selected model with evaluation outside training. */
static int run_experiment(Variant variant, const char *trace_path) {
    Experiment experiment;
    EpochResult epochs[EPOCHS];
    double peak_memory;
    double inference_time;
    experiment.variant = variant;

    if (variant == FORWARD) {
        ff_optimizer_init(&experiment.training.forward, model_seed);
    } else {
        r_optimizer_init(&experiment.training.recursive, model_seed);
    }

    if (!measure_learning(&experiment, epochs)
            || !measure_training_memory(&peak_memory)) {
        fputs("Training or resource measurement failed.\n", stderr);
        return EXIT_FAILURE;
    }

    Evaluation train = measure_training_loss(&experiment);
    Evaluation validation = measure_validation_loss(&experiment);

    if (!isfinite(train.loss) || !isfinite(validation.loss)
            || !measure_inference(&experiment, &inference_time)) {
        fputs("Final evaluation or inference timing failed.\n", stderr);
        return EXIT_FAILURE;
    }

    printf("model,%s\n", variant == FORWARD ? "forward" : "recursive");
    puts("epoch,samples,training_seconds,loss");

    for (size_t epoch = 0; epoch < EPOCHS; epoch++) {
        printf("%zu,%zu,%.9f,%.9f\n", epoch + 1, (epoch + 1) * EPOCH_RECORDS,
                epochs[epoch].seconds, epochs[epoch].loss);
    }

    printf("parameters,%zu\n", measure_parameters(&experiment));
    printf("training_peak_mib,%.6f\n", peak_memory);
    printf("training_loss,%.9f\ntraining_accuracy,%.9f\n",
            train.loss, train.accuracy);
    printf("validation_loss,%.9f\nvalidation_accuracy,%.9f\n",
            validation.loss, validation.accuracy);
    printf("inference_us,%.6f\n", inference_time);

    FILE *trace_file = NULL;

    if (trace_path != NULL) {
        trace_file = fopen(trace_path, "w");

        if (trace_file == NULL) {
            perror(trace_path);
            return EXIT_FAILURE;
        }
    }

    bool diagnosed = analyze_inference(&experiment, trace_file);
    int closed = trace_file == NULL ? 0 : fclose(trace_file);

    if (!diagnosed || closed != 0) {
        fputs("Inference trace failed.\n", stderr);
        return EXIT_FAILURE;
    }

    putchar('\n');
    return EXIT_SUCCESS;
}


static int run_forward(const char *trace_path) {
    return run_experiment(FORWARD, trace_path);
}


static int run_recursive(const char *trace_path) {
    return run_experiment(RECURSIVE, trace_path);
}


int main(int argc, char **argv) {
    if (argc == 2 || (argc == 4 && strcmp(argv[2], "--trace") == 0)) {
        const char *trace_path = argc == 4 ? argv[3] : NULL;

        if (strcmp(argv[1], "--forward") == 0) {
            return run_forward(trace_path);
        }

        if (strcmp(argv[1], "--recursive") == 0) {
            return run_recursive(trace_path);
        }
    }

    fprintf(stderr, "Usage: %s --forward|--recursive [--trace PATH]\n",
            argv[0]);
    return EXIT_FAILURE;
}
