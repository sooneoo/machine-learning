/** @file spn_r1.c @brief Isolated phase search using the baseline kernels. */
#include <math.h>
#include <inttypes.h>
#include <string.h>
#include <stdlib.h>
#include "spn/spn_r1.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/dense.h"
#include "hal/hal.h"

enum { TRIES = 24, MUTANTS = 4 };

typedef struct {
    Spn_Optimizer model;
    Dataset data;
    Spn_Score score;
    Spn_Cost cost;
    size_t epoch;
#ifdef SPN_R2
    R2_Observation observation;
#endif
} R1_Candidate;

typedef struct {
    Spn_Edit edit;
    R1_Quality q;
    Spn_Cost cost;
    size_t attempt, depth;
    double seconds;
    const char *reason;
    bool valid, done, eligible;
} R1_Trial;

typedef struct {
    Spn_Cost total;
    size_t proposals, invalid, rejected, failures, accepted;
#ifdef SPN_R2
    R2_Context *r2;
#endif
} R1_Account;


static const char *phase_name(R1_Phase p) {
    static const char *names[] = {"growth", "stabilize", "compress", "fixed"};
    return names[p];
}


static double clock_now(void) {
    double seconds = 0;
    hal_clock(&seconds);
    return seconds;
}


static R1_Quality quality(const R1_Candidate *c) {
    const Spn_Network *n = &c->model.network;
    return (R1_Quality){n->param_count, spn_work(n), spn_memory(n),
        n->plan.features, c->score.correct, c->score.loss};
}


static bool save(const R1_Candidate *c, const char *directory,
        const char *name, size_t cp) {
    char path[512];
    int length = snprintf(path, sizeof(path), "%s/%s-%02zu.graph", directory,
            name, cp);
    return length > 0 && (size_t)length < sizeof(path)
            && spn_save(&c->model, path);
}


#ifdef SPN_R2
static void score_r2(R1_Candidate *c, R2_Context *context) {
    double start = clock_now();
    c->score = spn_score(&c->model.network,&c->data,IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
    r2_work_add(&context->quality,(Spn_Diagnostic_Work){
        .samples=IRIS_VALIDATION_COUNT,.forward=IRIS_VALIDATION_COUNT,
        .forward_fma=IRIS_VALIDATION_COUNT*c->model.network.nodes_count,
        .seconds=clock_now()-start});
}


static void observe_r2(R1_Candidate *c, const R1_Config *config, size_t cp,
        size_t attempt, const char *point, bool perturb, bool apply) {
    if (config->r2 == NULL) {
        return;
    }
    c->observation = r2_observe(config->r2,&c->model,&c->data,config->limit,
            cp,attempt,point,apply && config->r2->simplify,perturb);
    if (c->observation.changed) {
        score_r2(c,config->r2);
    }
}


static bool functional_r2(const R1_Candidate *c, const R1_Config *config) {
    return r2_functional(config->r2,c->observation);
}
#endif


static bool train(R1_Candidate *c, size_t epochs, R1_Account *account) {
    c->cost = (Spn_Cost){0};

    if (!r1_budget(account->total.samples, account->total.updates, epochs)) {
        c->cost.failure = "budget";
        return false;
    }

    bool ok = true;
    const char *cap_text=getenv("RSPN_WORK_CAP");
    size_t cap=cap_text ? strtoull(cap_text,NULL,10) : SIZE_MAX;

    if (cap_text) {
        size_t used=account->total.forward_fma+account->total.backward_nodes;
        c->cost.limit_work=true;
        c->cost.work_limit=used<cap ? cap-used : 0;
    }
    for (size_t i = 0; i < epochs; i++) {
        if (!spn_epoch(&c->model, &c->data, &c->cost, c->epoch + 1)) {
            ok = false;
            break;
        }
        c->epoch++;
    }

    if (ok) {
#ifdef SPN_R2
        if (account->r2 != NULL) {
            score_r2(c,account->r2);
        } else
#endif
        {
            c->score = spn_score(&c->model.network, &c->data, IRIS_TRAIN_COUNT,
                    IRIS_VALIDATION_COUNT);
        }
        if (!isfinite(c->score.loss)) {
            c->cost.failure = "validation";
            c->cost.failure_epoch = c->epoch;
            ok = false;
        }
    }

    Spn_Cost *sum = &account->total;
    sum->samples += c->cost.samples;
    sum->forward_fma += c->cost.forward_fma;
    sum->backward_nodes += c->cost.backward_nodes;
    sum->updates += c->cost.updates;
    sum->seconds += c->cost.seconds;
    sum->activation = fmax(sum->activation, c->cost.activation);
    sum->gradient = fmax(sum->gradient, c->cost.gradient);
    sum->norm = fmax(sum->norm, c->cost.norm);
#ifdef SPN_R2
    if (account->r2) {
        account->r2->training_forward_fma += c->cost.forward_fma;
        account->r2->training_backward_nodes += c->cost.backward_nodes;
    }
#endif
    return ok;
}


static bool neutral(const R1_Candidate *base, const R1_Candidate *mutant,
        R1_Account *account) {
#ifdef SPN_R2
    double start = account->r2 ? clock_now() : 0;
    Spn_Diagnostic_Work work = {0};
#else
    (void)account;
#endif
    for (size_t i = 0; i < IRIS_TRAIN_COUNT + IRIS_VALIDATION_COUNT; i++) {
        const float *x = base->data.records[i].X;
        float a[NN_CLASSES], b[NN_CLASSES];
        spn_logits(&base->model.network, x, a);
        spn_logits(&mutant->model.network, x, b);
#ifdef SPN_R2
        work.samples += 2;
        work.forward += 2;
        work.forward_fma += spn_work(&base->model.network)
                + spn_work(&mutant->model.network);
#endif

        for (size_t j = 0; j < NN_CLASSES; j++) {
            if (!(fabsf(a[j]-b[j]) <= 2e-6f + 2e-6f*fabsf(a[j]))) {
#ifdef SPN_R2
                if (account->r2) {
                    work.seconds = clock_now()-start;
                    r2_work_add(&account->r2->quality,work);
                }
#endif
                return false;
            }
        }
    }
    return true;
}


static void sensitivity(const R1_Candidate *c, double result[NN_INPUT_COUNT]) {
    const Spn_Network *n = &c->model.network;
    Fma_Graph g = spn_graph(n);
    Fma_Plan plan = spn_plan(n);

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
                result[k] = fmax(result[k], fabsf(dx[k]));
            }
        }
    }
}


static void trial(const R1_Trial *t, size_t cp, R1_Phase phase,
        bool selected, bool control) {
    printf("r1_candidate,%zu,%zu,%s,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32
            ",%d,%d,%d,%d,%d,%s,%zu,%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,"
            "%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%zu,%zu,%s\n",
            cp, t->attempt, phase_name(phase),
            control ? "control" : spn_mutation_name(t->edit.kind),
            t->edit.source, t->edit.target, t->edit.replacement,
            t->edit.neutral, t->valid, t->done, t->eligible, selected,
            t->reason, t->q.parameters, t->q.nodes, t->q.memory, t->q.mask,
            t->depth, t->q.correct, t->q.loss, r1_cost(t->q),
            t->cost.samples, t->cost.updates, t->cost.seconds, t->seconds,
            t->cost.activation, t->cost.gradient, t->cost.norm,
            t->cost.failure_epoch, t->cost.failure_batch,
            t->cost.failure ? t->cost.failure : "");
}


static const char *quality_reason(R1_Quality q, R1_Quality anchor,
        const R1_Config *config) {
    if (!r1_quality(q, false)) {
        return "accuracy";
    }
    if (config->require_full && q.mask != 15) {
        return "feature_mask";
    }
    if (q.correct + 1 < anchor.correct) {
        return "anchor_accuracy";
    }
    if (q.loss > anchor.loss + config->tolerance) {
        return "anchor_loss";
    }
    return "eligible";
}


static double growth_value(R1_Quality q, const R1_Config *config, size_t cp) {
    double ramp = config->gradual && cp > 10
            ? fmin(1.0, (double)(cp - 10) / 5.0) : 0;
    return q.loss + ramp * r1_cost(q);
}


static bool search_interval(R1_Candidate *current, const R1_Config *config,
        R1_Phase phase, R1_Quality anchor, size_t cp, uint64_t *rng,
        R1_Account *account, const char **stop) {
    static const Spn_Mutation reductions[] = {SPN_REWIRE, SPN_REMOVE_NODE,
        SPN_REMOVE_PARAMETER, SPN_SHARE_NODE, SPN_SHARE_PARAMETER, SPN_CLEAN};
    R1_Candidate base = *current;
    R1_Candidate control = base;
    R1_Candidate winner = base;
    R1_Trial records[TRIES + 1] = {0};
    size_t used = 1, valid = 0, selected = SIZE_MAX;
    double start = clock_now();
#ifdef SPN_R2
    observe_r2(&control,config,cp,0,"candidate-before",false,true);
#endif
    bool control_done = train(&control, R1_FINE, account);
#ifdef SPN_R2
    if (control_done) {
        observe_r2(&control,config,cp,0,"candidate-after",false,true);
    }
#endif
    R1_Quality cq = quality(&control);
    records[0] = (R1_Trial){.q = cq, .cost = control.cost,
        .depth = control.model.network.plan.depth, .valid = true,
        .done = control_done, .seconds = clock_now()-start,
        .eligible = control_done,
        .reason = control_done ? "control" : "numeric"};

    if (!control_done) {
        trial(&records[0], cp, phase, false, true);
        account->failures++;
        *stop = control.cost.failure ? control.cost.failure : "control_failure";
        return false;
    }

    bool control_eligible = r1_admissible(cq, anchor, config->tolerance,
            config->require_full);
#ifdef SPN_R2
    control_eligible = control_eligible && functional_r2(&control,config);
#endif
    if (phase == R1_GROW || control_eligible) {
        winner = control;
        selected = 0;
    } else {
        records[0].eligible = false;
        records[0].reason = quality_reason(cq, anchor, config);
#ifdef SPN_R2
        if (strcmp(records[0].reason,"eligible") == 0) {
            records[0].reason = "functional_mask";
        }
#endif
    }

    double best = phase == R1_GROW ? growth_value(cq, config, cp)
            : INFINITY;
    double best_loss = INFINITY;

    for (size_t i = 1; i <= TRIES && valid < MUTANTS; i++) {
        if (!r1_budget(account->total.samples, account->total.updates,
                R1_FINE)) {
            break;
        }

        start = clock_now();
        R1_Candidate mutant = base;
        mutant.cost = (Spn_Cost){0};
        R1_Trial *row = &records[used++];
        row->attempt = i;
        Spn_Mutation kind = phase == R1_GROW
                ? (Spn_Mutation)(nn_random_next(rng) % 2)
                : reductions[nn_random_next(rng) % 6];
        account->proposals++;
        if (config->recurrence) {
            if (phase==R1_GROW && nn_random_next(rng)%3==0)
                kind=SPN_ADD_DELAY;
            else if (phase==R1_COMPRESS && nn_random_next(rng)%7==0)
                kind=SPN_DROP_DELAY;
        }
        bool ok = (r1_operation(phase, kind) || kind==SPN_ADD_DELAY || kind==SPN_DROP_DELAY)
                && spn_mutate(&mutant.model, kind, rng, config->limit,
                        true, &row->edit);
        row->q = quality(&mutant);
        row->depth = mutant.model.network.plan.depth;
        row->reason = "invalid_graph_or_operation";

        if (ok && row->edit.neutral && !neutral(&base, &mutant, account)) {
            ok = false;
            row->reason = "nonneutral";
        }

#ifdef SPN_R2
        if (ok) {
            observe_r2(&mutant,config,cp,i,"candidate-before",false,true);
            row->q = quality(&mutant);
            row->depth = mutant.model.network.plan.depth;
        }
#endif
        if (ok && phase == R1_GROW && config->require_full
                && (row->q.mask & quality(&base).mask) != quality(&base).mask) {
            ok = false;
            row->reason = "lost_feature";
        }

        if (!ok) {
            account->invalid++;
            row->seconds = clock_now()-start;
            continue;
        }

        row->valid = true;
        valid++;
        row->done = train(&mutant, R1_FINE, account);
#ifdef SPN_R2
        if (row->done) {
            observe_r2(&mutant,config,cp,i,"candidate-after",false,true);
        }
#endif
        row->cost = mutant.cost;
        row->q = quality(&mutant);
        row->seconds = clock_now()-start;
        row->reason = "numeric";

        if (!row->done) {
            if (row->cost.failure && strcmp(row->cost.failure,"work_budget")==0) {
                row->reason="work_budget";
                break;
            }
            account->failures++;
            continue;
        }

        if (phase == R1_GROW) {
            double value = growth_value(row->q, config, cp);
            row->eligible = value < growth_value(cq, config, cp) - 1e-5;
            row->reason = row->eligible ? "eligible" : "no_improvement";
            if (row->eligible && value < best) {
                best = value;
                winner = mutant;
                selected = i;
            }
        } else {
            row->eligible = r1_reduction(row->q, cq, anchor,
                    config->tolerance, config->require_full);
            row->reason = quality_reason(row->q, anchor, config);
#ifdef SPN_R2
            if (row->eligible && !functional_r2(&mutant,config)) {
                row->eligible = false;
                row->reason = "functional_mask";
            }
#endif

            if (!row->eligible && strcmp(row->reason, "eligible") == 0) {
                row->reason = "cost";
            }

            double k = r1_cost(row->q);
            if (row->eligible && (k < best || (k == best
                    && row->q.loss < best_loss))) {
                best = k;
                best_loss = row->q.loss;
                winner = mutant;
                selected = i;
            }
        }
    }

    for (size_t i = 0; i < used; i++) {
        bool chosen = records[i].attempt == selected;
        if (chosen) {
            records[i].reason = "accepted";
        } else if (records[i].eligible) {
            records[i].reason = "better_candidate";
        }
        if (i != 0 && records[i].done && !chosen) {
            account->rejected++;
        }
        trial(&records[i], cp, phase, chosen, i == 0);
    }

    if (selected == SIZE_MAX) {
        *stop = "no_admissible_candidate";
        return false;
    }

    account->accepted += selected != 0;
    *current = winner;
    printf("r1_selected,%zu,%zu\n", cp, selected);
    return true;
}


static void checkpoint(const R1_Candidate *c, const R1_Account *account,
        R1_Phase phase, size_t cp, double wall, Spn_Cost interval) {
    R1_Quality q = quality(c);
#ifdef SPN_R2
    double start = account->r2 ? clock_now() : 0;
#endif
    Spn_Score t = spn_score(&c->model.network, &c->data, 0, IRIS_TRAIN_COUNT);
    double dx[NN_INPUT_COUNT] = {0};
    sensitivity(c, dx);
#ifdef SPN_R2
    if (account->r2) {
        r2_work_add(&account->r2->quality,(Spn_Diagnostic_Work){
            .samples=IRIS_TRAIN_COUNT+IRIS_VALIDATION_COUNT,
            .forward=IRIS_TRAIN_COUNT+IRIS_VALIDATION_COUNT,
            .backward=2*IRIS_VALIDATION_COUNT,
            .forward_fma=(IRIS_TRAIN_COUNT+IRIS_VALIDATION_COUNT)*q.nodes,
            .backward_nodes=2*IRIS_VALIDATION_COUNT*q.nodes,
            .seconds=clock_now()-start});
    }
#endif
    printf("rspn_work,%zu,%zu,%zu\n",cp,account->total.forward_fma,account->total.backward_nodes);
    printf("r1_epoch,%zu,%zu,%s,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
            "%zu,%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,"
            "%.9g,%.9g,%.9g,%.9g\n", cp, c->epoch, phase_name(phase),
            account->total.samples, account->total.updates,
            account->total.seconds, wall, t.loss,
            (double)t.correct / IRIS_TRAIN_COUNT, q.loss,
            (double)q.correct / IRIS_VALIDATION_COUNT, q.parameters, q.nodes,
            3*q.nodes+NN_CLASSES, q.mask, q.memory,
            c->model.network.plan.depth, r1_cost(q), interval.activation,
            interval.gradient, interval.norm, dx[0], dx[1], dx[2], dx[3]);
}


static void predict(const void *model, const float *x, float *logits) {
    spn_logits(model, x, logits);
}


static bool finish(const R1_Candidate *current, const R1_Candidate *best,
        const R1_Account *account, double wall, const char *stop,
        bool numeric, bool compressed, bool anchored) {
    const Spn_Network *n = &current->model.network;
    double peak;

    if (!hal_peak_resident(&peak)) {
        return false;
    }
    printf("r1_result,%zu,%zu,%zu,%.9g,%.9g,%zu,%zu,%zu,%zu,%zu,%d,%d,%d,"
            "%s,%.9g,%.9g,%.9g,%.9g,%zu,%zu,%zu\n", current->epoch,
            account->total.samples, account->total.updates,
            account->total.seconds, wall, account->accepted,
            account->proposals, account->invalid, account->rejected,
            account->failures, numeric, compressed, anchored, stop, peak,
            account->total.activation, account->total.gradient,
            account->total.norm, sizeof(*n), sizeof(Spn_Optimizer),
            8*sizeof(R1_Candidate)+sizeof(Spn_Optimizer)
                    + (TRIES+1)*sizeof(R1_Trial)+sizeof(Dataset));

    R1_Quality q = quality(current);
    double dx[NN_INPUT_COUNT] = {0};
    sensitivity(current, dx);
    printf("r1_final,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g\n",
            q.parameters, q.nodes, 3*n->nodes_count+NN_CLASSES, q.mask, q.memory,
            n->plan.depth, q.correct, q.loss, dx[0], dx[1], dx[2], dx[3]);

    printf("rspn_graph,%zu,%zu,%u,%zu\n",n->nodes_count,spn_work(n),n->steps,(size_t)n->delayed);
    const Model_Ops ops = {.infer = predict,
        .size = {.parameters = n->param_count,
            .model_bytes = n->param_count*sizeof(float),
            .gradient_bytes = SPN_PARAMS*sizeof(float),
            .moments_bytes = 2*SPN_PARAMS*sizeof(float),
            .control_bytes = 2*SPN_PARAMS*sizeof(float),
            .trace_bytes = SPN_NODES*8*sizeof(float),
            .backward_bytes = (SPN_NODES*8+2*NN_CLASSES)*sizeof(float),
            .inference_bytes = (n->plan.slots ? n->plan.slots : 1)
                    * sizeof(float)}};
    Learning learning = {.training_seconds = account->total.seconds,
        .peak_mib = peak, .best_epoch = best->epoch,
        .best_accuracy = (double)best->score.correct/IRIS_VALIDATION_COUNT,
        .best_loss = best->score.loss,
        .activation_max = account->total.activation,
        .gradient = {.max_abs = account->total.gradient,
            .squared_norm = account->total.norm*account->total.norm}};
    benchmark_epochs = current->epoch;
    const Condition condition = {.validation_only = true};
    return benchmark_finish(&condition, &ops, &current->data, n,
            &best->model.network, &learning);
}


bool spn_r1_search(const R1_Config *config, Dataset *data) {
    R1_Candidate current = {.data = *data};
    R1_State state = {.mode = config->mode};
    R1_Account account = {0};
    uint64_t rng = config->seed ^ UINT64_C(0xb78d04e129d43f51);

#ifdef SPN_R2
    double initial_wall = config->r2 ? clock_now() : 0;
    account.r2 = config->r2;
    bool initialized;
    if (config->locked_original != NULL) {
        initialized = r2_locked(&current.model,config->locked_original,
                config->locked_target,config->seed);
        state.phase = R1_FIXED;
    } else {
        initialized = spn_init(&current.model,false,config->seed);
    }
#else
    bool initialized = spn_init(&current.model,false,config->seed);
#endif
    if (initialized && config->steps) {
        current.model.network.steps=config->steps;
        initialized=spn_prepare(&current.model.network,config->limit);
    }
    if (!initialized || !save(&current, config->directory, "initial", 0)) {
        return false;
    }

    current.score = spn_score(&current.model.network, data, IRIS_TRAIN_COUNT,
            IRIS_VALIDATION_COUNT);
#ifdef SPN_R2
    if (config->r2) {
        r2_work_add(&config->r2->quality,(Spn_Diagnostic_Work){
            .samples=IRIS_VALIDATION_COUNT,.forward=IRIS_VALIDATION_COUNT,
            .forward_fma=IRIS_VALIDATION_COUNT*current.model.network.nodes_count});
        observe_r2(&current,config,0,0,"initial",true,true);
    }
#endif
    R1_Candidate best = current;
    R1_Candidate anchor = current;
    bool anchored = false, compressed = false, numeric = true;
    const char *stop = "budget_complete";
    double wall = clock_now();
#ifdef SPN_R2
    if (config->r2) {
        wall = initial_wall;
    }
#endif

    for (size_t cp = 1; cp <= R1_CHECKPOINTS; cp++) {
        R1_Phase phase = state.phase;
        R1_Candidate previous = current;
        bool mutate = phase == R1_GROW || phase == R1_COMPRESS;
        size_t epochs = mutate ? R1_INTERVAL - R1_FINE : R1_INTERVAL;
        double begin = clock_now();
        size_t samples_before = account.total.samples;
        size_t updates_before = account.total.updates;
        bool trained = train(&current, epochs, &account);
        Spn_Cost interval = current.cost;
        printf("r1_work,%zu,%s,%zu,%zu,%.9g,%d,%s,%.9g,%.9g,%.9g\n",
                cp, phase_name(phase), interval.samples, interval.updates,
                interval.seconds, trained,
                interval.failure ? interval.failure : "",
                interval.activation, interval.gradient, interval.norm);

#ifdef SPN_R2
        if (trained && mutate) {
            observe_r2(&current,config,cp,0,"base",false,true);
        }
#endif
        if (trained && mutate) {
            trained = search_interval(&current, config, phase, quality(&anchor),
                    cp, &rng, &account, &stop);
            interval.activation = fmax(interval.activation,
                    current.cost.activation);
            interval.gradient = fmax(interval.gradient, current.cost.gradient);
            interval.norm = fmax(interval.norm, current.cost.norm);
        }

        if (!trained) {
            if (strcmp(stop, "no_admissible_candidate") != 0) {
                stop = current.cost.failure ? current.cost.failure : stop;
                numeric = strcmp(stop,"work_budget")==0 || strcmp(stop,"budget")==0;
            }
            current = previous;
            printf("r1_rollback,%zu,%zu,%s\n", cp, current.epoch, stop);
            printf("r1_interval,%zu,%s,%zu,%zu,%zu,%.9g,rollback\n", cp,
                    phase_name(phase), current.epoch,
                    account.total.samples - samples_before,
                    account.total.updates - updates_before, clock_now()-begin);
            printf("r1_transition,%zu,%s,stop,%s,%.9g\n", cp,
                    phase_name(phase), stop, clock_now()-begin);
            break;
        }

#ifdef SPN_R2
        observe_r2(&current,config,cp,0,"checkpoint",true,true);
#endif
        checkpoint(&current, &account, phase, cp, clock_now()-wall, interval);

        if (!save(&current, config->directory, phase_name(phase), cp)) {
            return false;
        }

        if (current.score.loss < best.score.loss) {
            best = current;
        }

        bool good = r1_quality(quality(&current), config->require_full);
#ifdef SPN_R2
        good = good && functional_r2(&current,config);
#endif
        if (phase == R1_STABILIZE && good && (!anchored
                || current.score.loss < anchor.score.loss)) {
            anchor = current;
            anchored = true;
        }

        R1_Phase next = r1_advance(&state, cp, good);

        if (phase == R1_GROW && next == R1_COMPRESS) {
            anchor = current;
            anchored = true;
        }

        if (next == R1_COMPRESS && phase != R1_COMPRESS) {
            if (!anchored || !good) {
                state.phase = next = R1_FIXED;
            } else {
                if (!save(&anchor, config->directory, "anchor", cp)) {
                    return false;
                }
                R1_Quality q = quality(&anchor);
                printf("r1_anchor,%zu,%zu,%zu,%zu,%zu,%zu,%.9g\n", cp,
                        anchor.epoch, q.parameters, q.nodes, q.memory,
                        q.correct, q.loss);
                if (!r1_admissible(quality(&current), q, config->tolerance,
                        config->require_full)) {
                    current = anchor;
                    printf("r1_rollback,%zu,%zu,anchor_restore\n", cp,
                            anchor.epoch);
                }
            }
        }

        if (phase == R1_STABILIZE && next == R1_FIXED && anchored
                && !save(&anchor, config->directory, "stabilized-best", cp)) {
            return false;
        }

        compressed |= phase == R1_COMPRESS;
        printf("r1_interval,%zu,%s,%zu,%zu,%zu,%.9g,completed\n", cp,
                phase_name(phase), current.epoch,
                account.total.samples - samples_before,
                account.total.updates - updates_before, clock_now()-begin);

        if (next != phase || (cp == 15 && state.late)) {
            printf("r1_transition,%zu,%s,%s,%s,%.9g\n", cp, phase_name(phase),
                    phase_name(next), state.late ? "late_growth" :
                    good ? "quality_gate" : "quality_failed",
                    clock_now()-begin);
        }
    }

#ifdef SPN_R2
    observe_r2(&current,config,R1_CHECKPOINTS+1,0,"final",true,false);
    r2_totals(config->r2);
#endif
    return save(&current, config->directory, "final", 0)
            && save(&best, config->directory, "best", best.epoch / R1_INTERVAL)
            && finish(&current, &best, &account, clock_now()-wall, stop,
                    numeric, compressed, anchored);
}
