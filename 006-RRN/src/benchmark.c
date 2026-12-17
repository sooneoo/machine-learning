/** @file benchmark.c
 *  @brief Common Iris quality, timing, diagnostic and memory measurements.
 */
#include <float.h>
#include <math.h>

#include "benchmark/benchmark.h"
#include "hal/hal.h"
#include "nn/detail/dense.h"

enum { INPUTS = 128, PASSES = 24, SERIES = 7, SINGLE_REPEATS = 256 };
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
        "The reference uses IEEE binary32");
static const unsigned int thresholds[BENCH_TARGETS] = {80, 85, 90, 92, 93};

typedef struct {
    double loss;
    double soft_loss;
    double objective;
    double soft_steps;
    size_t correct;
    size_t soft_correct;
    Numeric activations;
} Evaluation;


void numeric_add(Numeric *stats, float value) {
    if (isnan(value)) {
        stats->nan_count++;
    } else if (isinf(value)) {
        stats->inf_count++;
    } else {
        stats->max_abs = fmax(stats->max_abs, fabsf(value));
        stats->squared_norm += (double)value * (double)value;
    }
}


static bool invalid(Numeric stats) {
    return stats.nan_count != 0 || stats.inf_count != 0;
}


static bool fail(size_t epoch, size_t batch, const char *reason) {
    printf("failure,%zu,%zu,%s\n", epoch, batch, reason);
    return false;
}


static void measure_stability(size_t epoch, Numeric activations,
        Numeric gradient, Numeric state) {
    printf("stability,%zu,%.9g,%.9g,%.9g,%zu,%zu,%zu,%zu,%zu,%zu\n",
            epoch, activations.max_abs, gradient.max_abs,
            sqrt(gradient.squared_norm), activations.nan_count,
            activations.inf_count, gradient.nan_count, gradient.inf_count,
            state.nan_count, state.inf_count);
}


/** @brief Report actual hard paths at checkpoints and complete soft traces. */
static void route_sample(const Dataset *data, size_t row, size_t epoch,
        const char *checkpoint, const char *split, size_t target,
        RRN_Result result, double hard_loss, size_t hard_class,
        const RRN_Trace *trace, double soft_loss, size_t soft_class,
        const Condition *condition) {
    printf("route,%s,%s,%zu,%zu,%zu,%zu,%zu,%d,%zu,%.9g,",
            checkpoint, split, epoch, data->source_row[row], target,
            result.steps, result.router_calls, result.stopped_by_router,
            hard_class, hard_loss);

    if (condition->adaptive) {
        printf("%.9g,%.9g,%.9g,%zu,%.9g\n", soft_loss,
                trace->objective, trace->expected_steps, soft_class,
                trace->loss[0]);
    } else {
        puts(",,,,");
    }

    for (size_t t = 0; t < condition->steps; t++) {
        printf("step,%s,%s,%zu,%zu,%zu,%.9g,%.9g,%.9g,", checkpoint, split,
                epoch, data->source_row[row], t + 1, trace->h[t][0],
                trace->h[t][1], trace->h[t][2]);

        if (condition->adaptive && t + 1 < condition->steps) {
            printf("%.9g,", trace->score[t]);
        } else {
            putchar(',');
        }

        printf("%.9g,%.9g,", trace->stop[t], trace->mass[t]);

        if (condition->adaptive || t + 1 == condition->steps) {
            printf("%.9g,", trace->loss[t]);
        } else {
            putchar(',');
        }

        printf("%d\n", result.steps == t + 1);
    }
}


static Evaluation evaluate(const Condition *condition, const Model_Ops *ops,
        const void *model, const Dataset *data, size_t first, size_t count,
        size_t epoch, const char *checkpoint, const char *split,
        bool diagnose) {
    Evaluation evaluation = {0};

    for (size_t row = first; row < first + count; row++) {
        const Dataset_Record *record = &data->records[row];
        size_t target = nn_argmax(record->Y);
        RRN_Result result = ops->infer(model, record->X);
        size_t hard_class = nn_argmax(result.logits);
        float delta[NN_CLASSES];
        double hard_loss = nn_loss(result.logits, record->Y, delta);
        evaluation.loss += hard_loss;
        evaluation.correct += hard_class == target;

        if (diagnose) {
            numeric_add(&evaluation.activations,
                    (float)ops->observe(model, record));
        }

        if (condition->adaptive || (checkpoint != NULL && ops->soft != NULL)) {
            RRN_Trace trace;
            ops->soft(model, record, &trace);
            size_t soft_class = hard_class;

            if (condition->adaptive) {
                float mixture[NN_CLASSES] = {0};

                for (size_t t = 0; t < condition->steps; t++) {
                    for (size_t j = 0; j < NN_CLASSES; j++) {
                        mixture[j] += trace.mass[t] * trace.probabilities[t][j];
                    }
                }

                soft_class = nn_argmax(mixture);
                evaluation.soft_loss += trace.expected_loss;
                evaluation.objective += trace.objective;
                evaluation.soft_steps += trace.expected_steps;
                evaluation.soft_correct += soft_class == target;
            }

            if (checkpoint != NULL) {
                route_sample(data, row, epoch, checkpoint, split, target,
                        result, hard_loss, hard_class, &trace,
                        trace.expected_loss, soft_class, condition);
            }
        }
    }

    evaluation.loss /= (double)count;
    evaluation.soft_loss /= (double)count;
    evaluation.objective /= (double)count;
    evaluation.soft_steps /= (double)count;
    return evaluation;
}


static void print_evaluation(const Condition *condition, const char *checkpoint,
        const char *split, size_t epoch, Evaluation score, size_t count) {
    printf("quality,%s,%s,%zu,%.9g,%.9g,", checkpoint, split, epoch,
            score.loss, (double)score.correct / (double)count);

    if (condition->adaptive) {
        printf("%.9g,%.9g,%.9g,%.9g\n", score.soft_loss, score.objective,
                score.soft_steps, (double)score.soft_correct / (double)count);
    } else {
        puts(",,,");
    }
}


static void merge_activations(Numeric *to, Numeric from) {
    to->max_abs = fmax(to->max_abs, from.max_abs);
    to->nan_count += from.nan_count;
    to->inf_count += from.inf_count;
}


bool benchmark_train(const Condition *condition, const Model_Ops *ops,
        Dataset *data, void *optimizer, void *final, void *best,
        Learning *learning) {
    *learning = (Learning){.best_loss = INFINITY, .best_accuracy = -1.0};
    ops->snapshot(optimizer, final);
    Evaluation initial = evaluate(condition, ops, final, data, IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT, 0, "initial", "validation", true);
    print_evaluation(condition, "initial", "validation", 0, initial,
            IRIS_VALIDATION_COUNT);

    if (!isfinite(initial.loss) || invalid(initial.activations)) {
        measure_stability(0, initial.activations, (Numeric){0}, (Numeric){0});
        return fail(0, 0, "nonfinite_initial");
    }

    for (size_t epoch = 1; epoch <= BENCH_EPOCHS; epoch++) {
        double start;
        double end;
        double online_loss = 0.0;
        Numeric worst = {0};

        if (!hal_clock(&start)) {
            return fail(epoch, 0, "clock");
        }

        dataset_shuffle(data);

        if (!hal_clock(&end)) {
            return fail(epoch, 0, "clock");
        }

        learning->training_seconds += end - start;

        for (size_t offset = 0; offset < IRIS_TRAIN_COUNT;) {
            size_t left = IRIS_TRAIN_COUNT - offset;
            size_t count = left < BENCH_BATCH ? left : BENCH_BATCH;
            size_t batch = offset / BENCH_BATCH + 1;
            Numeric gradient = {0};
            Numeric state = {0};

            if (!hal_clock(&start)) {
                return fail(epoch, batch, "clock");
            }

            double loss = ops->backward(optimizer, data, count);

            if (isfinite(loss)) {
                ops->update(optimizer, count);
            }

            if (!hal_clock(&end)) {
                return fail(epoch, batch, "clock");
            }

            learning->training_seconds += end - start;
            ops->inspect(optimizer, count, &gradient, &state);

            if (!isfinite(loss) || invalid(gradient) || invalid(state)) {
                Numeric activations = {0};

                if (!isfinite(loss)) {
                    numeric_add(&activations, (float)loss);
                }

                measure_stability(epoch, activations, gradient, state);
                return fail(epoch, batch, !isfinite(loss) ? "nonfinite_loss"
                        : invalid(gradient) ? "nonfinite_gradient"
                        : "nonfinite_parameter_or_moment");
            }

            worst.max_abs = fmax(worst.max_abs, gradient.max_abs);
            worst.squared_norm = fmax(worst.squared_norm,
                    gradient.squared_norm);
            online_loss += loss * (double)count;
            offset += count;
        }

        ops->snapshot(optimizer, final);
        const char *trace = epoch % 100 == 0 && epoch != BENCH_EPOCHS
                ? "interval" : NULL;
        Evaluation train = evaluate(condition, ops, final, data, 0,
                IRIS_TRAIN_COUNT, epoch, NULL, "train", true);
        Evaluation validation = evaluate(condition, ops, final, data,
                IRIS_TRAIN_COUNT, IRIS_VALIDATION_COUNT, epoch, trace,
                "validation", true);
        merge_activations(&train.activations, validation.activations);
        measure_stability(epoch, train.activations, worst, (Numeric){0});

        if (!isfinite(train.loss) || !isfinite(validation.loss)
                || !isfinite(train.objective) || !isfinite(validation.objective)
                || invalid(train.activations)) {
            return fail(epoch, 0, "nonfinite_evaluation");
        }

        learning->activation_max = fmax(learning->activation_max,
                train.activations.max_abs);
        learning->gradient.max_abs = fmax(learning->gradient.max_abs,
                worst.max_abs);
        learning->gradient.squared_norm = fmax(learning->gradient.squared_norm,
                worst.squared_norm);
        double validation_accuracy = (double)validation.correct
                / (double)IRIS_VALIDATION_COUNT;

        if (validation.loss < learning->best_loss) {
            learning->best_loss = validation.loss;
            learning->best_epoch = epoch;
            ops->snapshot(optimizer, best);
        }

        if (validation_accuracy > learning->best_accuracy) {
            learning->best_accuracy = validation_accuracy;
            learning->best_accuracy_epoch = epoch;
        }

        for (size_t i = 0; i < BENCH_TARGETS; i++) {
            if (learning->reached[i] == 0
                    && validation.correct * 100
                            >= IRIS_VALIDATION_COUNT * thresholds[i]) {
                learning->reached[i] = epoch;
                learning->reached_seconds[i] = learning->training_seconds;
            }
        }

        printf("epoch,%zu,%zu,%.9f,%.9f,%.9f,%.9f,%.9f,", epoch,
                epoch * IRIS_TRAIN_COUNT, online_loss / IRIS_TRAIN_COUNT,
                validation.loss, validation_accuracy,
                learning->training_seconds, train.loss);

        if (condition->adaptive) {
            printf("%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                    train.soft_loss, train.objective, train.soft_steps,
                    validation.soft_loss, validation.objective,
                    validation.soft_steps);
        } else {
            puts(",,,,,");
        }
    }

    return hal_peak_resident(&learning->peak_mib)
            || fail(BENCH_EPOCHS, 0, "peak_memory");
}


static double observation(const Model_Ops *ops, const void *model,
        const float input[NN_INPUT_COUNT], size_t pick, bool probabilities) {
    RRN_Result result = ops->infer(model, input);

    if (probabilities) {
        float output[NN_CLASSES];
        float maximum;
        nn_softmax(result.logits, output, &maximum);
        return output[pick];
    }

    return result.logits[pick] + (double)nn_argmax(result.logits);
}


static double median(const double source[SERIES]) {
    double values[SERIES];

    for (size_t i = 0; i < SERIES; i++) {
        size_t j = i;

        while (j > 0 && values[j - 1] > source[i]) {
            values[j] = values[j - 1];
            j--;
        }

        values[j] = source[i];
    }

    return values[SERIES / 2];
}


static bool measure_inference(const Model_Ops *ops, const void *model,
        const Dataset *data) {
    float inputs[INPUTS][NN_INPUT_COUNT];

    for (size_t i = 0; i < INPUTS; i++) {
        const Dataset_Record *record = &data->records[IRIS_TRAIN_COUNT
                + i % IRIS_VALIDATION_COUNT];

        for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
            inputs[i][j] = record->X[j];
        }
    }

    double checksum = 0.0;

    for (size_t mode = 0; mode < 2; mode++) {
        double seconds[SERIES];
        double sum = 0.0;

        for (size_t repeat = 0; repeat <= SERIES; repeat++) {
            double start;
            double end;

            if (!hal_clock(&start)) {
                return false;
            }

            for (size_t pass = 0; pass < PASSES; pass++) {
                for (size_t i = 0; i < INPUTS; i++) {
                    checksum += observation(ops, model, inputs[i],
                            (i + pass) % NN_CLASSES, mode != 0);
                }
            }

            if (!hal_clock(&end)) {
                return false;
            }

            if (repeat > 0) {
                double elapsed = (end - start) * 1e6 / (INPUTS * PASSES);
                seconds[repeat - 1] = elapsed;
                sum += elapsed;
            }
        }

        double med = median(seconds);
        printf("timing,%s,%.9g,%.9g,%.9g\n", mode == 0 ? "class" : "softmax",
                sum / SERIES, med, 1e6 / med);
    }

    for (size_t i = 0; i < IRIS_VALIDATION_COUNT; i++) {
        double elapsed[SERIES];

        for (size_t series = 0; series <= SERIES; series++) {
            double start;
            double end;

            if (!hal_clock(&start)) {
                return false;
            }

            for (size_t j = 0; j < SINGLE_REPEATS; j++) {
                checksum += observation(ops, model, inputs[i], j % NN_CLASSES,
                        false);
            }

            if (!hal_clock(&end)) {
                return false;
            }

            if (series > 0) {
                elapsed[series - 1] = (end - start) * 1e6 / SINGLE_REPEATS;
            }
        }

        printf("latency,%zu,%.9g\n",
                data->source_row[IRIS_TRAIN_COUNT + i], median(elapsed));
    }

    printf("checksum,%.12g\n", checksum);
    return isfinite(checksum);
}


bool benchmark_finish(const Condition *condition, const Model_Ops *ops,
        const Dataset *data, const void *final, const void *best,
        const Learning *learning) {
    if (!measure_inference(ops, final, data)) {
        return fail(BENCH_EPOCHS, 0, "inference_measurement");
    }

    const size_t counts[] = {IRIS_TRAIN_COUNT, IRIS_VALIDATION_COUNT,
        IRIS_TEST_COUNT};
    const char *const names[] = {"train", "validation", "test"};
    const char *const checkpoints[] = {"final", "best"};
    const void *const models[] = {final, best};
    size_t splits = condition->validation_only ? 2 : 3;

    for (size_t checkpoint = 0; checkpoint < 2; checkpoint++) {
        size_t first = 0;
        size_t epoch = checkpoint == 0 ? BENCH_EPOCHS : learning->best_epoch;

        for (size_t split = 0; split < splits; split++) {
            Evaluation score = evaluate(condition, ops, models[checkpoint],
                    data, first, counts[split], epoch, checkpoints[checkpoint],
                    names[split], false);

            if (!isfinite(score.loss) || !isfinite(score.objective)) {
                return fail(epoch, 0, "nonfinite_checkpoint");
            }

            print_evaluation(condition, checkpoints[checkpoint], names[split],
                    epoch, score, counts[split]);
            first += counts[split];
        }
    }

    for (size_t i = 0; i < BENCH_TARGETS; i++) {
        printf("threshold,%u,%zu,%.9g\n", thresholds[i], learning->reached[i],
                learning->reached_seconds[i]);
    }

    Model_Size size = ops->size;
    size_t budget = size.model_bytes + size.gradient_bytes + size.moments_bytes
            + size.control_bytes + size.trace_bytes + size.backward_bytes
            + 2 * size.model_bytes + sizeof(*data);
    printf("memory,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
            size.parameters, size.model_bytes, size.gradient_bytes,
            size.moments_bytes, size.control_bytes, size.trace_bytes,
            size.backward_bytes, size.inference_bytes, sizeof(*data), budget);
    printf("result,%.9g,%.9g,%zu,%zu,%.9g,%.9g,%.9g,%.9g\n",
            learning->training_seconds, learning->peak_mib,
            learning->best_epoch, learning->best_accuracy_epoch,
            learning->best_accuracy, learning->activation_max,
            learning->gradient.max_abs, sqrt(learning->gradient.squared_norm));
    return fflush(stdout) == 0;
}
