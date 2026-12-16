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
#include "b/b_optimizer.h"
#include "pbn/pbn_optimizer.h"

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
    bool test_selected;
    bool mild_cubic;
    const char *stability_path;
    size_t diagnostic_interval;
    const char *coefficients_path;
    const char *activations_path;
    const char *path;
} Configuration;

_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24
        && FLT_MAX_EXP == 128, "Models require binary32");
_Static_assert(BENCH_REPEATS % 2 == 1, "Use an odd number of timing repeats");

typedef enum { FORWARD, BEZIER, PURE } Variant;

typedef union {
    FF_Optimizer forward;
    B_Optimizer bezier;
    PBN_Optimizer pure;
} Training;

typedef union {
    FF_Network forward;
    B_Network bezier;
    PBN_Network pure;
} Model;

typedef struct {
    Variant variant;
    Configuration config;
    Dataset *dataset;
    const FF_Network *forward;
    const B_Network *bezier;
    const PBN_Network *pure;
} Experiment;

typedef struct {
    double loss;
    double accuracy;
} Evaluation;

typedef struct {
    Model checkpoint;
    double best_loss;
    double best_accuracy;
    size_t loss_epoch;
    size_t accuracy_epoch;
    size_t reached[5];
    double reached_seconds[5];
} Scores;

static const unsigned int thresholds[] = {80, 85, 90, 92, 93};

#include "diagnostic.h"
#include "pbn_diagnostic.h"

static const char *const variant_name[] = {"forward", "bezier", "pbn"};
static const char *const variant_method[] = {
    "tanh", "cubic_bernstein", "pure_cubic_bernstein"
};


/** @brief Report the first invalid numerical state for this run. */
static bool numerical_failure(size_t epoch, size_t batch, const char *reason) {
    printf("numerical_failure,%zu,%zu,%s\n", epoch, batch, reason);
    fprintf(stderr, "Numerical failure at epoch %zu, batch %zu: %s.\n",
            epoch, batch, reason);
    return false;
}


static Evaluation evaluate(const Experiment *experiment,
        const Dataset_Record *records, size_t count);


/** @brief Train one variant and stream epoch loss and elapsed time. */
static bool measure_learning(const Experiment *experiment, Training *training,
        double *elapsed, Scores *scores, FILE *coefficients,
        FILE *activations, FILE *stability) {
    Dataset *dataset = experiment->dataset;
    double seconds = 0.0;

    bool observed = experiment->variant == PURE
            ? write_pbn_diagnostics(experiment, 0, coefficients, activations,
                    stability)
            : write_coefficients(experiment, coefficients, 0)
                    && write_activations(experiment, activations, 0)
                    && write_reference_norms(experiment, 0, stability);

    if (!observed) {
        return false;
    }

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
                    fprintf(stderr, "Nonfinite batch loss in epoch %zu.\n",
                            epoch + 1);
                    return false;
                }

                ff_optimizer_update(optimizer, experiment->config.rate);
            } else if (experiment->variant == BEZIER) {
                B_Optimizer *optimizer = &training->bezier;
                batch_loss = b_optimizer_backward(optimizer, dataset, count);

                if (!isfinite(batch_loss)) {
                    fprintf(stderr, "Nonfinite batch loss in epoch %zu.\n",
                            epoch + 1);
                    return false;
                }

                b_optimizer_update(optimizer, experiment->config.rate, false);
            } else {
                PBN_Optimizer *optimizer = &training->pure;
                size_t batch = offset / experiment->config.batch + 1;
                batch_loss = pbn_optimizer_backward(optimizer, dataset, count);

                if (!isfinite(batch_loss)) {
                    return numerical_failure(epoch + 1, batch,
                            "nonfinite_train_state_or_loss");
                }

                if (!pbn_network_finite(&optimizer->gradient)) {
                    return numerical_failure(epoch + 1, batch,
                            "nonfinite_gradient");
                }

                pbn_optimizer_update(optimizer, experiment->config.rate);

                if (!pbn_network_finite(&optimizer->model)
                        || !pbn_network_finite(&optimizer->first)
                        || !pbn_network_finite(&optimizer->second)) {
                    return numerical_failure(epoch + 1, batch,
                            "nonfinite_parameter_or_moment");
                }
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

        if (epoch == 0 || validation.loss < scores->best_loss) {
            scores->best_loss = validation.loss;
            scores->loss_epoch = epoch + 1;

            if (experiment->variant == FORWARD) {
                scores->checkpoint.forward = *experiment->forward;
            } else if (experiment->variant == BEZIER) {
                scores->checkpoint.bezier = *experiment->bezier;
            } else {
                scores->checkpoint.pure = *experiment->pure;
            }
        }

        if (epoch == 0 || validation.accuracy > scores->best_accuracy) {
            scores->best_accuracy = validation.accuracy;
            scores->accuracy_epoch = epoch + 1;
        }

        const size_t targets = sizeof(thresholds) / sizeof(thresholds[0]);

        for (size_t i = 0; i < targets; i++) {
            size_t correct = (size_t)(validation.accuracy
                    * IRIS_VALIDATION_COUNT + 0.5);

            if (scores->reached[i] == 0
                    && correct * 100 >= thresholds[i] * IRIS_VALIDATION_COUNT) {
                scores->reached[i] = epoch + 1;
                scores->reached_seconds[i] = seconds;
            }
        }

        if (!isfinite(validation.loss) || !model_finite(experiment)) {
            return numerical_failure(epoch + 1, 0, "nonfinite_validation");
        }

        if (printf("%zu,%zu,%.9f,%.9f,%.9f,%.9f\n", epoch + 1,
                        (epoch + 1) * IRIS_TRAIN_COUNT, seconds, mean_loss,
                        validation.loss, validation.accuracy) < 0
                || fflush(stdout) == EOF) {
            return false;
        }

        if ((epoch + 1) % experiment->config.diagnostic_interval == 0
                || epoch + 1 == experiment->config.epochs) {
            bool ok = experiment->variant == PURE
                    ? write_pbn_diagnostics(experiment, epoch + 1, coefficients,
                            activations, stability)
                    : write_coefficients(experiment, coefficients, epoch + 1)
                            && write_activations(experiment, activations,
                                    epoch + 1)
                            && write_reference_norms(experiment, epoch + 1,
                                    stability);

            if (!ok) {
                return false;
            }
        }
    }

    *elapsed = seconds;
    return true;
}


/** @brief Read the memory high-water mark before evaluation. */
static bool measure_training_memory(double *mebibytes) {
    return hal_peak_resident(mebibytes);
}


/** @brief Select the exact packed tensor count for the live model. */
static size_t measure_parameters(const Experiment *experiment) {
    const size_t model_bytes[] = {
        sizeof(FF_Network), sizeof(B_Network), sizeof(PBN_Network)
    };
    return model_bytes[experiment->variant] / sizeof(float);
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
        } else if (experiment->variant == BEZIER) {
            b_network_logits(experiment->bezier, record->X, logits);
        } else {
            pbn_network_logits(experiment->pure, record->X, logits);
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
        } else if (experiment->variant == BEZIER) {
            const B_Network *network = experiment->bezier;

            for (size_t pass = 0; pass < BENCH_PASSES; pass++) {
                for (size_t i = 0; i < BENCH_INPUTS; i++) {
                    float probabilities[NN_CLASSES];
                    b_network_forward(network, inputs[i], probabilities);
                    checksum += probabilities[(i + pass) % NN_CLASSES];
                }
            }
        } else {
            const PBN_Network *network = experiment->pure;

            for (size_t pass = 0; pass < BENCH_PASSES; pass++) {
                for (size_t i = 0; i < BENCH_INPUTS; i++) {
                    float probabilities[NN_CLASSES];
                    pbn_network_forward(network, inputs[i], probabilities);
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


/** @brief Keep the optimizer alive only during training and validation. */
static bool train(Experiment *experiment, Model *model, double *seconds,
        double *peak_memory, Scores *scores) {
    Training training;
    FILE *coefficients = open_diagnostics(experiment->config.coefficients_path,
            experiment->variant == PURE
                    ? pbn_coefficient_header : coefficient_header);
    FILE *activations = open_diagnostics(experiment->config.activations_path,
            experiment->variant == PURE
                    ? pbn_activation_header : activation_header);
    FILE *stability = open_diagnostics(experiment->config.stability_path,
            pbn_stability_header);

    if ((experiment->config.coefficients_path != NULL && coefficients == NULL)
            || (experiment->config.activations_path != NULL
                    && activations == NULL)
            || (experiment->config.stability_path != NULL
                    && stability == NULL)) {
        close_diagnostics(coefficients);
        close_diagnostics(activations);
        close_diagnostics(stability);
        return false;
    }

    if (experiment->variant == FORWARD) {
        ff_optimizer_init(&training.forward, experiment->config.model_seed);
        experiment->forward = &training.forward.model;
    } else if (experiment->variant == BEZIER) {
        b_optimizer_init(&training.bezier, experiment->config.model_seed);
        experiment->bezier = &training.bezier.model;
    } else {
        pbn_optimizer_init(&training.pure, experiment->config.model_seed,
                experiment->config.mild_cubic);
        experiment->pure = &training.pure.model;
    }

    bool trained = measure_learning(experiment, &training, seconds, scores,
            coefficients, activations, stability);
    bool coefficients_ok = close_diagnostics(coefficients);
    bool activations_ok = close_diagnostics(activations);
    bool stability_ok = close_diagnostics(stability);

    if (!trained || !coefficients_ok || !activations_ok || !stability_ok
            || !measure_training_memory(peak_memory)) {
        return false;
    }

    if (experiment->variant == FORWARD) {
        model->forward = training.forward.model;
        experiment->forward = &model->forward;
    } else if (experiment->variant == BEZIER) {
        model->bezier = training.bezier.model;
        experiment->bezier = &model->bezier;
    } else {
        model->pure = training.pure.model;
        experiment->pure = &model->pure;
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
    Scores scores = {0};
    double peak_memory;
    double inference_time;
    double inference_mean;
    double training_seconds;

    if (printf("model,%s\n", variant_name[variant]) < 0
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
            || printf("method,%s,softmax,cross_entropy,adam,0.9,0.999,1e-8\n",
                    variant_method[variant]) < 0
            || printf("initialization,%s\n", variant != PURE ? "reference"
                    : config.mild_cubic ? "mild_cubic" : "identity") < 0
            || printf("diagnostic_interval,%zu\n",
                    config.diagnostic_interval) < 0
            || puts(config.test_selected ? "evaluation,validation_and_test"
                    : "evaluation,validation_only") == EOF
            || puts("epoch,samples,training_seconds,loss,validation_loss,"
                    "validation_accuracy") == EOF
            || fflush(stdout) == EOF
            || !train(&experiment, &model, &training_seconds, &peak_memory,
                    &scores)) {
        fputs("Training, progress output or resource measurement failed.\n",
                stderr);
        return EXIT_FAILURE;
    }

    Evaluation train = measure_training_loss(&experiment);
    Evaluation validation = measure_validation_loss(&experiment);

    Experiment checkpoint = experiment;

    if (variant == FORWARD) {
        checkpoint.forward = &scores.checkpoint.forward;
    } else if (variant == BEZIER) {
        checkpoint.bezier = &scores.checkpoint.bezier;
    } else {
        checkpoint.pure = &scores.checkpoint.pure;
    }

    Evaluation best_train = measure_training_loss(&checkpoint);
    Evaluation best_validation = measure_validation_loss(&checkpoint);

    if (!isfinite(train.loss) || !isfinite(validation.loss)
            || !isfinite(best_train.loss) || !isfinite(best_validation.loss)
            || !measure_inference(&experiment, &inference_time,
                    &inference_mean)) {
        fputs("Final evaluation or inference timing failed.\n", stderr);
        return EXIT_FAILURE;
    }

    if (config.test_selected) {
        const Dataset_Record *held_out = dataset.records + IRIS_TRAIN_COUNT
                + IRIS_VALIDATION_COUNT;
        Evaluation test = evaluate(&experiment, held_out, IRIS_TEST_COUNT);
        Evaluation best_test = evaluate(&checkpoint, held_out, IRIS_TEST_COUNT);

        if (!isfinite(test.loss) || !isfinite(best_test.loss)) {
            return EXIT_FAILURE;
        }

        printf("test_loss,%.9f\ntest_accuracy,%.9f\n", test.loss,
                test.accuracy);
        printf("best_test_loss,%.9f\nbest_test_accuracy,%.9f\n",
                best_test.loss, best_test.accuracy);
    }

    const size_t parameters = measure_parameters(&experiment);
    const size_t macs = NN_HIDDEN_COUNT * NN_INPUT_COUNT
            + 2 * NN_STEPS * NN_HIDDEN_COUNT * NN_HIDDEN_COUNT
            + NN_CLASSES * NN_HIDDEN_COUNT;
    const size_t inference_activations =
            (NN_STEPS > 0 ? 3 : 1) * NN_HIDDEN_COUNT + 2 * NN_CLASSES;
    const size_t coeff_count = variant == FORWARD
            ? 0 : NN_ACTIVATIONS * NN_COEFFICIENTS;
    const size_t trace_sizes[] = {
        sizeof(NN_Trace), sizeof(B_Trace), sizeof(PBN_Trace)
    };
    const size_t trace_bytes = trace_sizes[variant];
    const size_t work_bytes = ((NN_STEPS > 0 ? 3 : 2) * NN_HIDDEN_COUNT
            + NN_CLASSES) * sizeof(float);
    const size_t optimizer_sizes[] = {
        sizeof(FF_Optimizer), sizeof(B_Optimizer), sizeof(PBN_Optimizer)
    };
    const size_t optimizer_bytes = optimizer_sizes[variant];
    printf("width,%d\ndepth,%d\nseed,%zu\n", NN_HIDDEN_COUNT, NN_STEPS,
            config.model_seed);
    printf("neurons,%d\nactivated_neurons,%d\nencoder_neurons,%d\n"
            "inner_neurons,%d\ndecoder_neurons,%d\n",
            NN_ACTIVATIONS + NN_CLASSES, NN_ACTIVATIONS, NN_HIDDEN_COUNT,
            NN_STEPS * NN_HIDDEN_COUNT, NN_CLASSES);
    printf("weights,%zu\nbiases,%d\nbezier_coefficients,%zu\n",
            macs, NN_ACTIVATIONS + NN_CLASSES, coeff_count);
    const size_t samples = config.epochs * IRIS_TRAIN_COUNT;
    printf("parameters,%zu\n", parameters);
    printf("parameter_bytes,%zu\ngradient_bytes,%zu\n",
            parameters * sizeof(float), parameters * sizeof(float));
    printf("adam_moment_bytes,%zu\nadam_control_bytes,%zu\n",
            2 * parameters * sizeof(float), 2 * sizeof(float) + sizeof(size_t));
    printf("model_bytes,%zu\ntraining_trace_bytes,%zu\n",
            parameters * sizeof(float), trace_bytes);
    printf("training_backward_workspace_bytes,%zu\n", work_bytes);
    printf("adam_bytes,%zu\n",
            optimizer_bytes - 2 * parameters * sizeof(float));
    printf("training_algorithm_bytes,%zu\n",
            optimizer_bytes + trace_bytes + work_bytes + sizeof(Dataset)
                    + sizeof(Scores));
    printf("inference_activation_bytes,%zu\n"
            "inference_model_workspace_bytes,%zu\n",
            inference_activations * sizeof(float),
            (parameters + inference_activations) * sizeof(float));
    const size_t backward_macs = NN_HIDDEN_COUNT * NN_INPUT_COUNT
            + 4 * NN_STEPS * NN_HIDDEN_COUNT * NN_HIDDEN_COUNT
            + 2 * NN_CLASSES * NN_HIDDEN_COUNT;
    printf("backward_dense_macs,%zu\n", backward_macs);
    printf("forward_macs,%zu\nforward_tanh,%d\nforward_exp,%d\n",
            macs, variant == PURE ? 0 : NN_ACTIVATIONS, NN_CLASSES);
    puts("derived_coefficient_bytes,0\nforward_activation_divisions,0"
            "\nbackward_activation_divisions,0");
    printf("loss_extra_subtractions,%d\nloss_extra_additions,1\nloss_log,1\n"
            "adam_step_divisions,3\nadam_parameter_divisions,%zu\n"
            "adam_parameter_sqrt,%zu\n", NN_CLASSES + 1, parameters,
            parameters);
    printf("forward_softmax_subtractions,%d\nforward_softmax_additions,%d\n"
            "forward_softmax_divisions,1\nforward_softmax_multiplications,%d\n"
            "forward_softmax_comparisons,%d\n", NN_CLASSES, NN_CLASSES,
            NN_CLASSES, NN_CLASSES - 1);
    printf("training_seconds,%.9f\ntraining_samples_per_second,%.6f\n",
            training_seconds, (double)samples / training_seconds);
    printf("forward_bezier,%zu\nforward_activation_multiplications,%zu\n"
            "forward_activation_additions_and_subtractions,%zu\n",
            coeff_count / NN_COEFFICIENTS,
            coeff_count / NN_COEFFICIENTS * (variant == PURE ? 12 : 13),
            coeff_count / NN_COEFFICIENTS * (variant == PURE ? 4 : 5));
    const int backward_mul[] = {2, 26, 21};
    const int backward_add[] = {1, 14, 11};
    printf("backward_activation_multiplications,%d\n"
            "backward_activation_additions_and_subtractions,%d\n",
            NN_ACTIVATIONS * backward_mul[variant],
            NN_ACTIVATIONS * backward_add[variant]);
    printf("best_validation_loss,%.9f\nbest_loss_epoch,%zu\n"
            "best_loss_validation_accuracy,%.9f\n"
            "best_validation_accuracy,%.9f\nbest_accuracy_epoch,%zu\n",
            scores.best_loss, scores.loss_epoch, best_validation.accuracy,
            scores.best_accuracy, scores.accuracy_epoch);
    printf("best_training_loss,%.9f\nbest_training_accuracy,%.9f\n",
            best_train.loss, best_train.accuracy);
    printf("loss_gap,%.9f\naccuracy_gap,%.9f\n"
            "best_loss_gap,%.9f\nbest_accuracy_gap,%.9f\n",
            validation.loss - train.loss, train.accuracy - validation.accuracy,
            best_validation.loss - best_train.loss,
            best_train.accuracy - best_validation.accuracy);

    puts("threshold,percent,reached,epoch,samples,training_seconds");

    for (size_t i = 0; i < sizeof(thresholds) / sizeof(thresholds[0]); i++) {
        if (scores.reached[i] == 0) {
            printf("threshold,%u,false,,,\n", thresholds[i]);
        } else {
            printf("threshold,%u,true,%zu,%zu,%.9f\n", thresholds[i],
                    scores.reached[i], scores.reached[i] * IRIS_TRAIN_COUNT,
                    scores.reached_seconds[i]);
        }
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


static int run_bezier(Configuration config, const char *trace_path) {
    return run_experiment(BEZIER, config, trace_path);
}


static int run_pbn(Configuration config, const char *trace_path) {
    return run_experiment(PURE, config, trace_path);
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
        .batch = BATCH, .model_seed = 42, .path = IRIS_DEFAULT_PATH,
        .diagnostic_interval = 100};
    const char *trace_path = NULL;
    Variant variant;

    if (argc < 2) {
        goto usage;
    }

    if (strcmp(argv[1], "--forward") == 0) {
        variant = FORWARD;
    } else if (strcmp(argv[1], "--bezier") == 0) {
        variant = BEZIER;
    } else if (strcmp(argv[1], "--pbn") == 0) {
        variant = PURE;
    } else {
        goto usage;
    }

    for (int i = 2; i < argc;) {
        const char *option = argv[i++];

        if (strcmp(option, "--mild-cubic") == 0) {
            config.mild_cubic = true;
            continue;
        }

        if (strcmp(option, "--test-selected") == 0) {
            config.test_selected = true;
            continue;
        }

        if (i >= argc) {
            goto usage;
        }

        const char *value = argv[i++];

        if (strcmp(option, "--trace") == 0) {
            trace_path = value;
        } else if (strcmp(option, "--coefficients") == 0) {
            config.coefficients_path = value;
        } else if (strcmp(option, "--activations") == 0) {
            config.activations_path = value;
        } else if (strcmp(option, "--stability") == 0) {
            config.stability_path = value;
        } else if (strcmp(option, "--diagnostic-interval") == 0) {
            if (!parse_size(value, SIZE_MAX, &config.diagnostic_interval)
                    || config.diagnostic_interval == 0) {
                goto usage;
            }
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

    if (variant == FORWARD && (config.coefficients_path != NULL
            || config.activations_path != NULL)) {
        goto usage;
    }

    if (variant == PURE) {
        return run_pbn(config, trace_path);
    }

    if (config.mild_cubic) {
        goto usage;
    }

    return variant == FORWARD ? run_forward(config, trace_path)
            : run_bezier(config, trace_path);

usage:
    fprintf(stderr, "Usage: %s --forward|--bezier|--pbn [--epochs N] "
            "[--lr RATE] [--batch N] [--seed N] [--test-selected] "
            "[--data PATH] "
            "[--trace PATH] [--coefficients PATH] [--activations PATH] "
            "[--diagnostic-interval N] [--stability PATH] [--mild-cubic]\n",
            argv[0]);
    return EXIT_FAILURE;
}
