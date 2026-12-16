/** @file main.c
 *  @brief Fixed-budget training, comparison measurements and trace capture.
 */
#include <errno.h>
#include <float.h>
#include <inttypes.h>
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
    EPOCHS = 1000,
    BATCH = 16,
    BENCH_INPUTS = 128,
    BENCH_PASSES = 24,
    BENCH_REPEATS = 7,
    TRACE_EXAMPLES_PER_CLASS = 4
};
static const uint64_t split_seed = UINT64_C(51);
static const uint64_t shuffle_seed = UINT64_C(0xa6c172e34b592d08);

typedef struct {
    size_t epochs;
    float rate;
    size_t batch;
    size_t model_seed;
    bool validation_only;
    const char *path;
} Configuration;

_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24
        && FLT_MAX_EXP == 128, "Models require binary32");
_Static_assert(BENCH_REPEATS % 2 == 1, "Use an odd number of timing repeats");

typedef enum { FORWARD, RECURSIVE } Variant;

typedef union {
    FF_Optimizer forward;
    R_Optimizer recursive;
} Training;

typedef union {
    FF_Network forward;
    R_Network recursive;
} Model;

typedef struct {
    Variant variant;
    Configuration config;
    Dataset *dataset;
    const FF_Network *forward;
    const R_Network *recursive;
} Experiment;

typedef struct {
    double loss;
    double accuracy;
} Evaluation;

typedef struct {
    double loss[NN_CLASSES][NN_STEPS + 1];
    size_t correct[NN_CLASSES][NN_STEPS + 1];
    size_t saturated[NN_CLASSES][NN_STEPS + 1];
    size_t predictions[NN_CLASSES];
    size_t count[NN_CLASSES];
} Diagnostic;

static Evaluation evaluate(const Experiment *experiment,
        const Dataset_Record *records, size_t count);


/** @brief Train one variant and stream epoch loss and elapsed time. */
static bool measure_learning(const Experiment *experiment, Training *training,
        double *elapsed) {
    Dataset *dataset = experiment->dataset;
    double seconds = 0.0;

    for (size_t epoch = 0; epoch < experiment->config.epochs; epoch++) {
        double loss = 0.0;
        double start;

        if (!hal_clock(&start)) {
            return false;
        }

        dataset_shuffle(dataset);

        for (size_t offset = 0; offset < IRIS_TRAIN_COUNT;) {
            size_t remaining = IRIS_TRAIN_COUNT - offset;
            size_t count = remaining < experiment->config.batch
                    ? remaining : experiment->config.batch;
            double batch_loss;

            if (experiment->variant == FORWARD) {
                FF_Optimizer *optimizer = &training->forward;
                batch_loss = ff_optimizer_backward(optimizer, dataset, count);

                if (!isfinite(batch_loss)) {
                    return false;
                }

                ff_optimizer_update(optimizer, experiment->config.rate);
            } else {
                R_Optimizer *optimizer = &training->recursive;
                batch_loss = r_optimizer_backward(optimizer, dataset, count);

                if (!isfinite(batch_loss)) {
                    return false;
                }

                r_optimizer_update(optimizer, experiment->config.rate);
            }

            loss += batch_loss * (double)count;
            offset += count;
        }

        double end;

        if (!hal_clock(&end)) {
            return false;
        }

        seconds += end - start;
        double mean_loss = loss / IRIS_TRAIN_COUNT;

        Evaluation validation = evaluate(experiment,
                dataset->records + IRIS_TRAIN_COUNT, IRIS_VALIDATION_COUNT);

        if (!isfinite(validation.loss)
                || printf("%zu,%zu,%.9f,%.9f,%.9f,%.9f\n", epoch + 1,
                        (epoch + 1) * IRIS_TRAIN_COUNT, seconds, mean_loss,
                        validation.loss, validation.accuracy) < 0
                || fflush(stdout) == EOF) {
            return false;
        }
    }

    *elapsed = seconds;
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
        const FF_Network *ff = experiment->forward;
        return ARRAY_COUNT(ff->encoder_weights) + ARRAY_COUNT(ff->encoder_bias)
                + NN_STEPS * (ARRAY_COUNT(ff->hidden_weights[0])
                + ARRAY_COUNT(ff->input_weights[0])
                + ARRAY_COUNT(ff->hidden_bias[0]))
                + ARRAY_COUNT(ff->decoder_weights)
                + ARRAY_COUNT(ff->decoder_bias);
    }

    const R_Network *r = experiment->recursive;
    return ARRAY_COUNT(r->encoder_weights) + ARRAY_COUNT(r->encoder_bias)
            + ARRAY_COUNT(r->hidden_weights) + ARRAY_COUNT(r->input_weights)
            + ARRAY_COUNT(r->hidden_bias)
            + ARRAY_COUNT(r->decoder_weights) + ARRAY_COUNT(r->decoder_bias);
#undef ARRAY_COUNT
}


/** @brief Evaluate a fixed dataset split with fixed, trained parameters. */
static Evaluation evaluate(const Experiment *experiment,
        const Dataset_Record *records, size_t count) {
    double loss = 0.0;
    size_t correct = 0;

    for (size_t i = 0; i < count; i++) {
        float logits[NN_CLASSES];
        float delta[NN_CLASSES];
        const Dataset_Record *record = &records[i];

        if (experiment->variant == FORWARD) {
            ff_network_logits(experiment->forward, record->X,
                    logits);
        } else {
            r_network_logits(experiment->recursive, record->X,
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


/** @brief Evaluate each standardized training record once. */
static Evaluation measure_training_loss(const Experiment *experiment) {
    return evaluate(experiment, experiment->dataset->records, IRIS_TRAIN_COUNT);
}


/** @brief Evaluate the fixed validation stream with the final parameters. */
static Evaluation measure_validation_loss(const Experiment *experiment) {
    return evaluate(experiment, experiment->dataset->records + IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
}


/** @brief Time warmed, single-sample inference on pre-encoded inputs. */
static bool measure_inference(const Experiment *experiment,
        double *microseconds, double *mean_us) {
    float inputs[BENCH_INPUTS][NN_INPUT_COUNT];
    double samples[BENCH_REPEATS];
    const Dataset_Record *records = experiment->dataset->records
            + IRIS_TRAIN_COUNT;
    double checksum = 0.0;

    for (size_t i = 0; i < BENCH_INPUTS; i++) {
        const Dataset_Record *record = &records[i % IRIS_VALIDATION_COUNT];
        memcpy(inputs[i], record->X, sizeof(inputs[i]));
    }

    /* The first repeat is warm-up. Variant selection stays outside the loop. */
    for (size_t repeat = 0; repeat <= BENCH_REPEATS; repeat++) {
        double start;

        if (!hal_clock(&start)) {
            return false;
        }

        if (experiment->variant == FORWARD) {
            const FF_Network *network = experiment->forward;

            for (size_t pass = 0; pass < BENCH_PASSES; pass++) {
                for (size_t i = 0; i < BENCH_INPUTS; i++) {
                    float probabilities[NN_CLASSES];
                    ff_network_forward(network, inputs[i], probabilities);
                    checksum += probabilities[(i + pass) % NN_CLASSES];
                }
            }
        } else {
            const R_Network *network = experiment->recursive;

            for (size_t pass = 0; pass < BENCH_PASSES; pass++) {
                for (size_t i = 0; i < BENCH_INPUTS; i++) {
                    float probabilities[NN_CLASSES];
                    r_network_forward(network, inputs[i], probabilities);
                    checksum += probabilities[(i + pass) % NN_CLASSES];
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

    double total = 0.0;

    for (size_t i = 0; i < BENCH_REPEATS; i++) {
        total += samples[i];
    }

    *microseconds = samples[BENCH_REPEATS / 2];
    *mean_us = total / BENCH_REPEATS;
    return true;
}


/** @brief Write a standardized Iris record and its decoded inner state. */
static void write_trace_row(FILE *file, size_t index, size_t step,
        const Dataset_Record *record, const NN_Trace *trace,
        const float logits[NN_CLASSES], const float probabilities[NN_CLASSES],
        float loss) {
    fprintf(file, "%zu,%zu,%zu,%.9g,", index, step,
            nn_argmax(record->Y), loss);

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        fprintf(file, "%s%.9g", i == 0 ? "" : " ", record->X[i]);
    }

    for (size_t i = 0; i < NN_HIDDEN_COUNT; i++) {
        fprintf(file, "%c%.9g", i == 0 ? ',' : ' ', trace->state[step][i]);
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        fprintf(file, "%c%.9g", i == 0 ? ',' : ' ', logits[i]);
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        fprintf(file, "%c%.9g", i == 0 ? ',' : ' ', probabilities[i]);
    }

    fputc('\n', file);
}


/** @brief Analyze intermediate decodes using frozen weights and validation. */
static bool analyze_inference(const Experiment *experiment, FILE *trace_file) {
    const Dataset_Record *records = experiment->dataset->records
            + IRIS_TRAIN_COUNT;
    Diagnostic summary = {0};

    if (trace_file != NULL) {
        fputs("source_row,step,target,loss,features,state,"
                "logits,probabilities\n", trace_file);
    }

    for (size_t i = 0; i < IRIS_VALIDATION_COUNT; i++) {
        NN_Trace trace;
        const Dataset_Record *record = &records[i];
        size_t group = nn_argmax(record->Y);

        if (experiment->variant == FORWARD) {
            ff_network_trace(experiment->forward, record->X,
                    &trace);
        } else {
            r_network_trace(experiment->recursive, record->X,
                    &trace);
        }

        for (size_t step = 0; step <= NN_STEPS; step++) {
            float logits[NN_CLASSES];
            float probabilities[NN_CLASSES];
            float maximum;

            if (step == NN_STEPS) {
                memcpy(logits, trace.logits, sizeof(logits));
            } else if (experiment->variant == FORWARD) {
                ff_network_decode(experiment->forward,
                        trace.state[step], logits);
            } else {
                r_network_decode(experiment->recursive,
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
                    && summary.count[group] < TRACE_EXAMPLES_PER_CLASS) {
                size_t source = experiment->dataset->source_row[
                        IRIS_TRAIN_COUNT + i];
                write_trace_row(trace_file, source, step, record, &trace,
                        logits, probabilities, loss);
            }
        }

        summary.count[group]++;
    }

    puts("decode,class,step,samples,loss,accuracy,saturated_fraction");

    for (size_t group = 0; group < NN_CLASSES; group++) {
        const double count = (double)summary.count[group];

        if (count > 0) {
            for (size_t step = 0; step <= NN_STEPS; step++) {
                printf("decode,%zu,%zu,%zu,%.9f,%.9f,%.9f\n", group, step,
                        summary.count[group], summary.loss[group][step] / count,
                        (double)summary.correct[group][step] / count,
                        (double)summary.saturated[group][step]
                                / (count * NN_HIDDEN_COUNT));
            }
        }
    }

    puts("predicted_class,class,count");

    for (size_t node = 0; node < NN_CLASSES; node++) {
        printf("predicted_class,%zu,%zu\n", node, summary.predictions[node]);
    }

    return trace_file == NULL || !ferror(trace_file);
}


/** @brief Keep the optimizer alive only during training and validation. */
static bool train(Experiment *experiment, Model *model, double *seconds,
        double *peak_memory) {
    Training training;

    if (experiment->variant == FORWARD) {
        ff_optimizer_init(&training.forward, experiment->config.model_seed);
        experiment->forward = &training.forward.model;
    } else {
        r_optimizer_init(&training.recursive, experiment->config.model_seed);
        experiment->recursive = &training.recursive.model;
    }

    if (!measure_learning(experiment, &training, seconds)
            || !measure_training_memory(peak_memory)) {
        return false;
    }

    if (experiment->variant == FORWARD) {
        model->forward = training.forward.model;
        experiment->forward = &model->forward;
    } else {
        model->recursive = training.recursive.model;
        experiment->recursive = &model->recursive;
    }

    return true;
}


/** @brief Run the selected model with evaluation outside training. */
static int run_experiment(Variant variant, Configuration config,
        const char *trace_path) {
    Dataset dataset;

    if (!dataset_load(&dataset, config.path, split_seed, shuffle_seed)) {
        fprintf(stderr, "Cannot load a complete Iris dataset from %s.\n",
                config.path);
        return EXIT_FAILURE;
    }

    Experiment experiment = {
        .variant = variant, .config = config, .dataset = &dataset
    };
    Model model;
    double peak_memory;
    double inference_time;
    double inference_mean;
    double training_seconds;

    if (printf("model,%s\n", variant == FORWARD ? "forward" : "recursive") < 0
            || printf("config,epochs,%zu,lr,%.9g,input,%d,hidden,%d,"
                    "classes,%d,steps,%d,batch,%zu,epoch_records,%d,"
                    "validation_records,%d,test_records,%d,fp_bits,32\n",
                    config.epochs, config.rate, NN_INPUT_COUNT,
                    NN_HIDDEN_COUNT, NN_CLASSES, NN_STEPS, config.batch,
                    IRIS_TRAIN_COUNT, IRIS_VALIDATION_COUNT,
                    IRIS_TEST_COUNT) < 0
            || printf("seeds,model,%zu,split,%" PRIu64
                    ",shuffle,%" PRIu64 "\n",
                    config.model_seed, split_seed, shuffle_seed) < 0
            || puts("method,tanh,softmax,cross_entropy,adam,0.9,0.999,1e-8")
                    == EOF
            || puts(config.validation_only ? "evaluation,validation_only"
                    : "evaluation,validation_and_test") == EOF
            || puts("epoch,samples,training_seconds,loss,validation_loss,"
                    "validation_accuracy") == EOF
            || fflush(stdout) == EOF
            || !train(&experiment, &model, &training_seconds, &peak_memory)) {
        fputs("Training, progress output or resource measurement failed.\n",
                stderr);
        return EXIT_FAILURE;
    }

    Evaluation train = measure_training_loss(&experiment);
    Evaluation validation = measure_validation_loss(&experiment);

    Evaluation test = {0};

    if (!config.validation_only) {
        const Dataset_Record *held_out = dataset.records + IRIS_TRAIN_COUNT
                + IRIS_VALIDATION_COUNT;
        test = evaluate(&experiment, held_out, IRIS_TEST_COUNT);
    }

    if (!isfinite(train.loss) || !isfinite(validation.loss)
            || !isfinite(test.loss)
            || !measure_inference(&experiment, &inference_time,
                    &inference_mean)) {
        fputs("Final evaluation or inference timing failed.\n", stderr);
        return EXIT_FAILURE;
    }

    const size_t parameters = measure_parameters(&experiment);
    const size_t macs = NN_HIDDEN_COUNT * NN_INPUT_COUNT
            + 2 * NN_STEPS * NN_HIDDEN_COUNT * NN_HIDDEN_COUNT
            + NN_CLASSES * NN_HIDDEN_COUNT;
    const size_t inference_activations = 3 * NN_HIDDEN_COUNT + 2 * NN_CLASSES;
    const size_t samples = config.epochs * IRIS_TRAIN_COUNT;
    printf("parameters,%zu\n", parameters);
    printf("parameter_bytes,%zu\ngradient_bytes,%zu\n",
            parameters * sizeof(float), parameters * sizeof(float));
    printf("adam_moment_bytes,%zu\nadam_control_bytes,%zu\n",
            2 * parameters * sizeof(float), 2 * sizeof(float) + sizeof(size_t));
    printf("training_trace_bytes,%zu\n", sizeof(NN_Trace));
    printf("training_backward_workspace_bytes,%zu\n",
            (3 * NN_HIDDEN_COUNT + NN_CLASSES) * sizeof(float));
    printf("inference_activation_bytes,%zu\n"
            "inference_model_workspace_bytes,%zu\n",
            inference_activations * sizeof(float),
            (parameters + inference_activations) * sizeof(float));
    const size_t backward_macs = NN_HIDDEN_COUNT * NN_INPUT_COUNT
            + 4 * NN_STEPS * NN_HIDDEN_COUNT * NN_HIDDEN_COUNT
            + 2 * NN_CLASSES * NN_HIDDEN_COUNT;
    printf("backward_dense_macs,%zu\n", backward_macs);
    printf("forward_macs,%zu\nforward_tanh,%d\nforward_exp,%d\n",
            macs, (NN_STEPS + 1) * NN_HIDDEN_COUNT, NN_CLASSES);
    printf("forward_softmax_subtractions,%d\nforward_softmax_additions,%d\n"
            "forward_softmax_divisions,1\nforward_softmax_multiplications,%d\n"
            "forward_softmax_comparisons,%d\n", NN_CLASSES, NN_CLASSES,
            NN_CLASSES, NN_CLASSES - 1);
    printf("training_seconds,%.9f\ntraining_samples_per_second,%.6f\n",
            training_seconds, (double)samples / training_seconds);
    if (!config.validation_only) {
        printf("test_loss,%.9f\ntest_accuracy,%.9f\n", test.loss,
                test.accuracy);
    }

    printf("training_peak_mib,%.6f\n", peak_memory);
    printf("training_loss,%.9f\ntraining_accuracy,%.9f\n",
            train.loss, train.accuracy);
    printf("validation_loss,%.9f\nvalidation_accuracy,%.9f\n",
            validation.loss, validation.accuracy);
    printf("inference_mean_us,%.6f\n", inference_mean);
    printf("inference_us,%.6f\ninference_samples_per_second,%.6f\n",
            inference_time, 1e6 / inference_time);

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


static int run_forward(Configuration config, const char *trace_path) {
    return run_experiment(FORWARD, config, trace_path);
}


static int run_recursive(Configuration config, const char *trace_path) {
    return run_experiment(RECURSIVE, config, trace_path);
}


/** @brief Parse a decimal override without accepting overflow or a suffix. */
static bool parse_size(const char *text, size_t limit, size_t *value) {
    char *end;
    errno = 0;
    uintmax_t parsed = strtoumax(text, &end, 10);

    if (*text < '0' || *text > '9' || *end != '\0' || errno == ERANGE
            || parsed > limit) {
        return false;
    }

    *value = (size_t)parsed;
    return true;
}


int main(int argc, char **argv) {
    Configuration config = {.epochs = EPOCHS, .rate = 0.001f,
        .batch = BATCH, .model_seed = 42, .path = IRIS_DEFAULT_PATH};
    const char *trace_path = NULL;
    Variant variant;

    if (argc < 2) {
        goto usage;
    }

    if (strcmp(argv[1], "--forward") == 0) {
        variant = FORWARD;
    } else if (strcmp(argv[1], "--recursive") == 0) {
        variant = RECURSIVE;
    } else {
        goto usage;
    }

    for (int i = 2; i < argc;) {
        const char *option = argv[i++];

        if (strcmp(option, "--validation-only") == 0) {
            config.validation_only = true;
            continue;
        }

        if (i >= argc) {
            goto usage;
        }

        const char *value = argv[i++];

        if (strcmp(option, "--trace") == 0) {
            trace_path = value;
        } else if (strcmp(option, "--epochs") == 0) {
            if (!parse_size(value, SIZE_MAX / IRIS_TRAIN_COUNT, &config.epochs)
                    || config.epochs == 0) {
                goto usage;
            }
        } else if (strcmp(option, "--lr") == 0) {
            char *end;
            errno = 0;
            config.rate = strtof(value, &end);

            if (end == value || *end != '\0' || errno == ERANGE
                    || !isfinite(config.rate) || config.rate <= 0.0f) {
                goto usage;
            }
        } else if (strcmp(option, "--batch") == 0) {
            if (!parse_size(value, IRIS_TRAIN_COUNT, &config.batch)
                    || config.batch == 0) {
                goto usage;
            }
        } else if (strcmp(option, "--seed") == 0) {
            if (!parse_size(value, SIZE_MAX, &config.model_seed)) {
                goto usage;
            }
        } else if (strcmp(option, "--data") == 0) {
            config.path = value;
        } else {
            goto usage;
        }
    }

    return variant == FORWARD ? run_forward(config, trace_path)
            : run_recursive(config, trace_path);

usage:
    fprintf(stderr, "Usage: %s --forward|--recursive [--epochs N] [--lr RATE] "
            "[--batch N] [--seed N] [--validation-only] [--data PATH] "
            "[--trace PATH]\n", argv[0]);
    return EXIT_FAILURE;
}
