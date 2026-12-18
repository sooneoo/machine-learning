/** @file spn_benchmark.c */
#include <math.h>
#include <inttypes.h>
#include <string.h>
#include "spn/spn_benchmark.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/dense.h"
#include "hal/hal.h"

enum { INTERVAL = 40, CHECKPOINTS = 25, MAX_TRIES = 24, MUTANTS = 4 };

typedef struct {
    Spn_Optimizer model;
    Dataset data;
    Spn_Cost cost;
    Spn_Score score;
} Candidate;


static double elapsed(void) {
    double time = 0;
    hal_clock(&time);
    return time;
}


static double objective(const Spn_Network *n, Spn_Score s, double penalty) {
    return s.loss + penalty * (0.02 * n->param_count / 11.0
            + 0.01 * n->nodes_count / 8.0 + 0.005 * spn_memory(n) / 208.0);
}


static bool snapshot(const Spn_Optimizer *s, const char *dir,
        const char *kind, size_t checkpoint) {
    char path[512];
    int written = snprintf(path, sizeof(path), "%s/%s-%02zu.graph",
            dir, kind, checkpoint);
    return written > 0 && (size_t)written < sizeof(path) && spn_save(s, path);
}


static bool train(Candidate *c, size_t start, size_t epochs) {
    c->cost = (Spn_Cost){0};
    for (size_t epoch = 0; epoch < epochs; epoch++) {
        if (!spn_epoch(&c->model, &c->data, &c->cost, start + epoch + 1)) {
            return false;
        }
    }
    c->score = spn_score(&c->model.network, &c->data, IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
    if (!isfinite(c->score.loss)) {
        c->cost.failure = "validation";
        c->cost.failure_epoch = start + epochs;
        return false;
    }
    return true;
}


static void add_cost(Spn_Cost *sum, Spn_Cost cost) {
    sum->samples += cost.samples;
    sum->updates += cost.updates;
    sum->seconds += cost.seconds;
    sum->activation = fmax(sum->activation, cost.activation);
    sum->gradient = fmax(sum->gradient, cost.gradient);
    sum->norm = fmax(sum->norm, cost.norm);
}


static bool neutral(const Candidate *base, const Candidate *next) {
    for (size_t i = 0; i < IRIS_TRAIN_COUNT + IRIS_VALIDATION_COUNT; i++) {
        const float *x = base->data.records[i].X;
        float a[NN_CLASSES], b[NN_CLASSES];
        spn_logits(&base->model.network, x, a);
        spn_logits(&next->model.network, x, b);
        for (size_t j = 0; j < NN_CLASSES; j++) {
            if (!(fabsf(a[j]-b[j]) <= 2e-6f + 2e-6f*fabsf(a[j]))) {
                return false;
            }
        }
    }
    return true;
}


static void log_candidate(size_t checkpoint, size_t attempt, const char *kind,
        Spn_Edit edit, bool valid, bool complete, const Candidate *c,
        double penalty, double time) {
    const Spn_Network *n = &c->model.network;
    printf("candidate,%zu,%zu,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32
            ",%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,"
            "%zu,%zu,%s\n",
            checkpoint, attempt, kind, edit.source, edit.target,
            edit.replacement, edit.neutral, valid, complete, n->param_count,
            n->nodes_count, (size_t)n->plan.features, c->cost.samples,
            c->cost.updates,
            complete ? c->score.loss : NAN,
            complete ? (double)c->score.correct / IRIS_VALIDATION_COUNT : NAN,
            complete ? objective(n, c->score, penalty) : NAN,
            c->cost.seconds, time, c->cost.failure_epoch, c->cost.failure_batch,
            c->cost.failure ? c->cost.failure : "");
}


static void trace(const Candidate *c, size_t epoch, Spn_Cost total,
        double penalty, double wall, size_t accepted) {
    const Spn_Network *n = &c->model.network;
    Spn_Score training = spn_score(n, &c->data, 0, IRIS_TRAIN_COUNT);
    printf("epoch,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%zu,%zu,%zu,"
            "%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g\n", epoch, total.samples,
            total.updates, total.seconds, wall, training.loss,
            (double)training.correct / IRIS_TRAIN_COUNT, c->score.loss,
            (double)c->score.correct / IRIS_VALIDATION_COUNT,
            n->param_count, n->nodes_count, 3*n->nodes_count+NN_CLASSES,
            n->plan.depth, n->plan.slots, (size_t)n->plan.features,
            spn_memory(n),
            accepted, objective(n, c->score, penalty), total.activation,
            total.gradient, total.norm);
}


static void predict(const void *context, const float *x, float *logits) {
    spn_logits(context, x, logits);
}


static bool finish(const Candidate *c, const Candidate *best, Spn_Cost total,
        size_t best_epoch, double wall, size_t accepted, size_t proposals,
        size_t invalid, size_t rejected, size_t failures, bool test,
        const Learning *progress) {
    const Spn_Network *n = &c->model.network;
    Fma_Graph g = spn_graph(n);
    Fma_Plan plan = spn_plan(n);
    double peak;

    if (!hal_peak_resident(&peak)) {
        return false;
    }

    printf("search,%zu,%zu,%.9g,%.9g,%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,%.9g\n",
            total.samples, total.updates, total.seconds, wall, accepted,
            proposals, invalid, rejected, failures, total.activation,
            total.gradient, total.norm);
    printf("spn_layout,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%u,%zu,%zu,%zu,%zu\n",
            n->param_count, n->nodes_count, 3*n->nodes_count+NN_CLASSES,
            plan.depth, plan.slots, plan.parameter_uses, plan.constant_uses,
            plan.features, spn_memory(n), sizeof(*n), sizeof(Spn_Optimizer),
            5*sizeof(Candidate)+sizeof(Spn_Optimizer)+sizeof(Dataset));
    double sensitivity[NN_INPUT_COUNT] = {0};

    for (size_t i = 0; i < IRIS_VALIDATION_COUNT; i++) {
        const float *x = c->data.records[IRIS_TRAIN_COUNT + i].X;
        float values[SPN_NODES * 8], logits[NN_CLASSES];
        fma_trace(&g, &plan, x, n->p, values, logits);
        for (size_t j = 0; j < 2; j++) {
            float dx[NN_INPUT_COUNT] = {0}, delta[NN_CLASSES] = {0};
            delta[j] = 1;
            delta[2] = -1;
            fma_backward(&g, &plan, x, n->p, values, delta, NULL, dx);
            for (size_t k = 0; k < NN_INPUT_COUNT; k++) {
                sensitivity[k] = fmax(sensitivity[k], fabsf(dx[k]));
            }
        }
    }
    printf("sensitivity,%.9g,%.9g,%.9g,%.9g\n", sensitivity[0],
            sensitivity[1], sensitivity[2], sensitivity[3]);
    const Model_Ops ops = {.infer = predict,
        .size = {.parameters = n->param_count,
            .model_bytes = n->param_count * sizeof(float),
            .gradient_bytes = SPN_PARAMS * sizeof(float),
            .moments_bytes = 2 * SPN_PARAMS * sizeof(float),
            .control_bytes = 2 * SPN_PARAMS * sizeof(float),
            .trace_bytes = SPN_NODES * sizeof(float),
            .backward_bytes = (SPN_NODES + 2*NN_CLASSES)*sizeof(float),
            .inference_bytes = (plan.slots > 0 ? plan.slots : 1)
                    * sizeof(float)}};
    Learning learning = *progress;
    learning.training_seconds = total.seconds;
    learning.peak_mib = peak;
    learning.best_epoch = best_epoch;
    learning.best_loss = best->score.loss;
    learning.activation_max = total.activation;
    learning.gradient.max_abs = total.gradient;
    learning.gradient.squared_norm = total.norm * total.norm;
    Condition condition = {.validation_only = !test};
    return benchmark_finish(&condition, &ops, &c->data, n,
            &best->model.network, &learning);
}


bool spn_search(const Spn_Config *config, Dataset *data) {
    Candidate current = {.data = *data};
    uint64_t seed = config->seed;
    bool locked = config->locked != NULL;

    if (locked) {
        if (!spn_load(&current.model, config->locked)) {
            return false;
        }
        Spn_Network *n = &current.model.network;
        for (size_t i = 0; i < n->param_count; i++) {
            float draw = (float)(nn_random_next(&seed) >> 40) * 0x1p-24f;
            n->p[i] = n->initial[i][0] + (2*draw-1)*n->initial[i][1];
            current.model.adam[i] = (Spn_Adam){.beta1=1,.beta2=1};
        }
    } else if (!spn_init(&current.model, config->affine, seed)) {
        return false;
    }

    if (current.model.network.param_count > config->limit
            || !snapshot(&current.model, config->directory, "initial", 0)) {
        return false;
    }

    current.score = spn_score(&current.model.network, data, IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
    Candidate best = current;
    Spn_Cost total = {0};
    size_t accepted = 0, proposals = 0, invalid = 0, rejected = 0, failures = 0;
    size_t best_epoch = 0;
    Learning progress = {0};
    double wall = elapsed();
    uint64_t rng = seed ^ UINT64_C(0xb78d04e129d43f51);
    bool random = strcmp(config->mode, "random") == 0;
    bool guided = !random && strcmp(config->mode, "reduced") != 0;
    size_t kinds = strcmp(config->mode, "growth") == 0 ? 2
            : strcmp(config->mode, "prune") == 0 ? 5 : SPN_MUTATIONS;

    for (size_t cp = 1; cp <= CHECKPOINTS; cp++) {
        size_t start = (cp-1)*INTERVAL;
        size_t fine = locked ? 0 : config->fine;
        if (!train(&current, start, INTERVAL-fine)) {
            printf("failure,%zu,%zu,%s\n", current.cost.failure_epoch,
                    current.cost.failure_batch, current.cost.failure);
            return false;
        }
        add_cost(&total, current.cost);
        size_t winner = 0;

        if (!locked) {
            Candidate base = current;
            Candidate control = base;
            double begin = elapsed();
            if (!train(&control, start+INTERVAL-fine, fine)) {
                printf("failure,%zu,%zu,%s\n", control.cost.failure_epoch,
                        control.cost.failure_batch, control.cost.failure);
                return false;
            }
            add_cost(&total, control.cost);
            log_candidate(cp, 0, "control", (Spn_Edit){0}, true, true,
                    &control, config->penalty, elapsed()-begin);
            current = control;
            double control_j = objective(&control.model.network, control.score,
                    config->penalty);
            double best_j = control_j;
            size_t valid = 0, picks = 1, complete = 0;

            for (size_t attempt = 1; attempt <= MAX_TRIES && valid < MUTANTS;
                    attempt++) {
                begin = elapsed();
                Candidate mutant = base;
                Spn_Mutation kind = (Spn_Mutation)(nn_random_next(&rng)%kinds);
                Spn_Edit edit;
                proposals++;
                mutant.cost = (Spn_Cost){0};
                bool ok = spn_mutate(&mutant.model, kind, &rng, config->limit,
                        guided, &edit);
                if (ok && edit.neutral) {
                    ok = neutral(&base, &mutant);
                }
                if (!ok) {
                    invalid++;
                    log_candidate(cp, attempt, spn_mutation_name(kind), edit,
                            false, false, &mutant, config->penalty,
                            elapsed()-begin);
                    continue;
                }
                valid++;
                bool done = train(&mutant, start+INTERVAL-fine, fine);
                add_cost(&total, mutant.cost);
                log_candidate(cp, attempt, spn_mutation_name(kind), edit, true,
                        done, &mutant, config->penalty, elapsed()-begin);
                if (!done) {
                    failures++;
                    continue;
                }
                complete++;
                double j = objective(&mutant.model.network, mutant.score,
                        config->penalty);
                bool take = random ? nn_random_next(&rng) % ++picks == 0
                        : j < control_j - 1e-5 && j < best_j;
                if (take) {
                    current = mutant;
                    best_j = j;
                    winner = attempt;
                }
            }

            accepted += winner != 0;
            rejected += complete - (winner != 0);
        }

        size_t epoch = cp * INTERVAL;
        printf("selected,%zu,%zu\n", cp, winner);
        trace(&current, epoch, total, config->penalty, elapsed()-wall,
                accepted);
        if (!snapshot(&current.model, config->directory, "checkpoint", cp)) {
            return false;
        }

        static const unsigned int thresholds[] = {80, 85, 90, 92, 93};
        double accuracy = (double)current.score.correct / IRIS_VALIDATION_COUNT;
        if (accuracy > progress.best_accuracy) {
            progress.best_accuracy = accuracy;
            progress.best_accuracy_epoch = epoch;
        }
        for (size_t i = 0; i < BENCH_TARGETS; i++) {
            if (!progress.reached[i] && current.score.correct * 100
                    >= thresholds[i] * IRIS_VALIDATION_COUNT) {
                progress.reached[i] = epoch;
                progress.reached_seconds[i] = total.seconds;
            }
        }

        if (current.score.loss < best.score.loss) {
            best = current;
            best_epoch = epoch;
        }
    }

    double search_wall = elapsed()-wall;
    return snapshot(&current.model, config->directory, "final", 25)
            && snapshot(&best.model, config->directory, "best", best_epoch / 40)
            && finish(&current, &best, total, best_epoch, search_wall, accepted,
                    proposals, invalid, rejected, failures, config->test,
                    &progress);
}


bool spn_evaluate_file(const char *path, Dataset *data) {
    Spn_Optimizer loaded;
    if (!spn_load(&loaded, path)) {
        return false;
    }
    size_t counts[] = {IRIS_TRAIN_COUNT, IRIS_VALIDATION_COUNT,
        IRIS_TEST_COUNT};
    const char *names[] = {"train","validation","test"};
    size_t start = 0;
    for (size_t i = 0; i < 3; i++) {
        Spn_Score score = spn_score(&loaded.network, data, start, counts[i]);
        printf("quality,selected,%s,0,%.9g,%.9g\n", names[i], score.loss,
                (double)score.correct/counts[i]);
        start += counts[i];
    }
    return true;
}
