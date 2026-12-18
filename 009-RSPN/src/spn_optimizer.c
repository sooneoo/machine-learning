/** @file spn_optimizer.c */
#include <string.h>
#include <inttypes.h>
#include <math.h>
#include "spn/spn_optimizer.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/dense.h"
#include "nn/detail/adam.h"
#include "hal/hal.h"


bool spn_init(Spn_Optimizer *self, bool affine, uint64_t seed) {
    *self = (Spn_Optimizer){0};
    Spn_Network *n = &self->network;
    n->next = 1;
    n->outputs[2] = SPN_ZERO;

    for (size_t j = 0; j < 2; j++) {
        n->outputs[j] = spn_parameter(n, 0, 0, 0);

        if (affine) {
            for (size_t x = 0; x < NN_INPUT_COUNT; x++) {
                float draw = (float)(nn_random_next(&seed) >> 40) * 0x1p-24f;
                Spn_Id p = spn_parameter(n, 2 * draw - 1, 0, 1);
                n->outputs[j] = spn_node(n, (Spn_Id)x, p, n->outputs[j]);
            }
        }
    }

    for (size_t i = 0; i < n->param_count; i++) {
        self->adam[i] = (Spn_Adam){.beta1 = 1, .beta2 = 1};
    }

    return spn_prepare(n, SPN_PARAMS);
}


static bool visit(const Spn_Network *n, Spn_Id id, uint8_t *nodes, bool *p) {
    size_t i;

    id &= ~SPN_DELAY;
    switch (id & SPN_KIND) {
        case SPN_PARAM:
            i = spn_parameter_index(n, id);
            if (i == SIZE_MAX) {
                return false;
            }
            p[i] = true;
            return true;
        case SPN_NODE:
            i = spn_node_index(n, id);
            if (i == SIZE_MAX) {
                return false;
            }
            if (nodes[i] != 0) {
                return true;
            }
            nodes[i] = 1;
            Spn_Node node = n->nodes[i];
            if (!visit(n, node.a, nodes, p)
                    || !visit(n, node.b, nodes, p)
                    || !visit(n, node.c, nodes, p)) {
                return false;
            }
            nodes[i] = 2;
            return true;
        case SPN_CONSTANT:
#ifdef SPN_R2
        {
            float value;
            return spn_constant_value(n, id, &value);
        }
#else
            return id - SPN_CONSTANT < SPN_CONST;
#endif
        default:
            return id < NN_INPUT_COUNT;
    }
}


bool spn_compact(Spn_Optimizer *self, size_t limit) {
    Spn_Network *n = &self->network;
    uint8_t nodes[SPN_NODES] = {0};
    bool parameters[SPN_PARAMS] = {0};

    if (n->nodes_count > SPN_NODES || n->param_count > SPN_PARAMS) {
        return false;
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        if (!visit(n, n->outputs[j], nodes, parameters)) {
            return false;
        }
    }

    size_t count = 0;

    for (size_t i = 0; i < n->nodes_count; i++) {
        if (nodes[i] != 0) {
            n->nodes[count++] = n->nodes[i];
        }
    }

    n->nodes_count = count;
    count = 0;

    for (size_t i = 0; i < n->param_count; i++) {
        if (parameters[i]) {
            n->ids[count] = n->ids[i];
            n->p[count] = n->p[i];
            n->initial[count][0] = n->initial[i][0];
            n->initial[count][1] = n->initial[i][1];
            self->adam[count++] = self->adam[i];
        }
    }

    n->param_count = count;
    return spn_prepare(n, limit);
}


Spn_Score spn_score(const Spn_Network *self, const Dataset *data,
        size_t start, size_t count) {
    Spn_Score score = {0};
    Fma_Graph g = spn_graph(self);
    Fma_Plan plan = spn_plan(self);

    for (size_t i = start; i < start + count; i++) {
        const Dataset_Record *row = &data->records[i];
        float logits[NN_CLASSES], delta[NN_CLASSES];
        fma_logits(&g, &plan, row->X, self->p, logits);
        score.loss += nn_loss(logits, row->Y, delta);
        score.correct += nn_argmax(logits) == nn_argmax(row->Y);
    }

    score.loss /= (double)count;
    return score;
}


bool spn_epoch(Spn_Optimizer *self, Dataset *data, Spn_Cost *cost,
        size_t epoch) {
    Spn_Network *n = &self->network;
    Fma_Graph g = spn_graph(n);
    Fma_Plan plan = spn_plan(n);
    double start, end;

    if (!hal_clock(&start)) {
        cost->failure = "clock";
        return false;
    }

    dataset_shuffle(data);

    for (size_t offset = 0; offset < IRIS_TRAIN_COUNT;) {
        size_t count = IRIS_TRAIN_COUNT - offset;
        if (count > BENCH_BATCH) {
            count = BENCH_BATCH;
        }

        size_t used=cost->forward_fma+cost->backward_nodes;
        size_t next=2*count*spn_work(n);
        if (cost->limit_work && (used>cost->work_limit
                || next>cost->work_limit-used)) {
            cost->failure="work_budget";
            goto failure;
        }

        float gradient[SPN_PARAMS] = {0};
        cost->failure_epoch = epoch;
        cost->failure_batch = offset / BENCH_BATCH + 1;

        for (size_t j = 0; j < count; j++) {
            const Dataset_Record *row = dataset_record(data);
            float values[SPN_NODES * 8], logits[NN_CLASSES], delta[NN_CLASSES];
            fma_trace(&g, &plan, row->X, n->p, values, logits);
            cost->samples++;
            cost->forward_fma += spn_work(n);

            for (size_t k = 0; k < spn_work(n); k++) {
                if (!isfinite(values[k])) {
                    cost->failure = "activation";
                    goto failure;
                }
                cost->activation = fmax(cost->activation, fabsf(values[k]));
            }

            if (!isfinite(nn_loss(logits, row->Y, delta))) {
                cost->failure = "loss";
                goto failure;
            }

            fma_backward(&g, &plan, row->X, n->p, values, delta,
                    gradient, NULL);
            cost->backward_nodes += spn_work(n);
        }

        double squared = 0;
        for (size_t i = 0; i < n->param_count; i++) {
            float mean = gradient[i] / (float)count;
            if (!isfinite(mean)) {
                cost->failure = "gradient";
                goto failure;
            }
            squared += (double)mean * mean;
            cost->gradient = fmax(cost->gradient, fabsf(mean));
        }
        cost->norm = fmax(cost->norm, sqrt(squared));

        cost->updates++;
        for (size_t i = 0; i < n->param_count; i++) {
            Spn_Adam *a = &self->adam[i];
            NN_AdamStep step = nn_adam_step(&a->beta1, &a->beta2,
                    count, BENCH_RATE);
            nn_adam_update(1, &n->p[i], &a->first, &a->second,
                    &gradient[i], step);

            if (!isfinite(n->p[i]) || !isfinite(a->first)
                    || !isfinite(a->second)) {
                cost->failure = "parameter_or_moment";
                goto failure;
            }
        }
        offset += count;
    }

    cost->failure_epoch = cost->failure_batch = 0;
    if (!hal_clock(&end)) {
        cost->failure = "clock";
        return false;
    }
    cost->seconds += end - start;
    return true;

failure:
    if (hal_clock(&end)) {
        cost->seconds += end - start;
    }
    return false;
}


bool spn_save(const Spn_Optimizer *self, const char *path) {
    FILE *f = fopen(path, "w");

    if (!f) {
        return false;
    }

    const Spn_Network *n = &self->network;
#ifdef SPN_R2
    if (n->steps > 1 || n->delayed) {
        fprintf(f, "SPN3 %zu %zu %" PRIu32 " %u %u\n", n->param_count,
                n->nodes_count,n->next,(unsigned)n->extra_defined,n->steps);
        for (size_t i=0;i<SPN_CONST-3;i++) {
            if (n->extra_defined & (1u<<i))
                fprintf(f,"c %zu %a\n",i+3,n->extra_constants[i]);
        }
    } else if (n->extra_defined != 0) {
        fprintf(f, "SPN2 %zu %zu %" PRIu32 " %u\n", n->param_count,
                n->nodes_count, n->next, (unsigned)n->extra_defined);
        for (size_t i = 0; i < SPN_CONST-3; i++) {
            if (n->extra_defined & (1u << i)) {
                fprintf(f, "c %zu %a\n", i+3, n->extra_constants[i]);
            }
        }
    } else
#endif
    {
        fprintf(f, "SPN1 %zu %zu %" PRIu32 "\n", n->param_count,
                n->nodes_count, n->next);
    }
    for (size_t i = 0; i < n->param_count; i++) {
        Spn_Adam a = self->adam[i];
        fprintf(f, "p %" PRIu32 " %a %a %a %a %a %a %a\n", n->ids[i],
                n->p[i], n->initial[i][0], n->initial[i][1],
                a.first, a.second, a.beta1, a.beta2);
    }
    for (size_t i = 0; i < n->nodes_count; i++) {
        Spn_Node v = n->nodes[i];
        fprintf(f, "n %" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 "\n",
                v.id, v.a, v.b, v.c);
    }
    fprintf(f, "o %" PRIu32 " %" PRIu32 " %" PRIu32 "\n",
            n->outputs[0], n->outputs[1], n->outputs[2]);
    bool ok = !ferror(f);
    return fclose(f) == 0 && ok;
}


bool spn_load(Spn_Optimizer *self, const char *path) {
    FILE *f = fopen(path, "r");

    if (!f) {
        return false;
    }

    *self = (Spn_Optimizer){0};
    Spn_Network *n = &self->network;
#ifdef SPN_R2
    char magic[5];
    bool ok = fscanf(f, "%4s %zu %zu %" SCNu32, magic, &n->param_count,
            &n->nodes_count, &n->next) == 4 && n->param_count <= SPN_PARAMS
            && n->nodes_count <= SPN_NODES && n->next > 0;
    if (ok && (strcmp(magic, "SPN2") == 0 || strcmp(magic,"SPN3")==0)) {
        unsigned mask;
        ok = fscanf(f, " %u", &mask) == 1 && mask < (1u << (SPN_CONST-3));
        if (ok) {
            n->extra_defined = (uint8_t)mask;
            if (strcmp(magic,"SPN3")==0) {
                unsigned steps;
                ok = fscanf(f," %u",&steps)==1 && steps>=1 && steps<=8;
                if (ok) n->steps=(uint8_t)steps;
            }
            for (size_t i = 0; ok && i < SPN_CONST-3; i++) {
                if (mask & (1u << i)) {
                    size_t index;
                    ok = fscanf(f, " c %zu %a", &index, &n->extra_constants[i])
                            == 2 && index == i+3
                            && isfinite(n->extra_constants[i]);
                }
            }
        }
    } else {
        ok = ok && strcmp(magic, "SPN1") == 0;
    }
#else
    bool ok = fscanf(f, "SPN1 %zu %zu %" SCNu32, &n->param_count,
            &n->nodes_count, &n->next) == 3 && n->param_count <= SPN_PARAMS
            && n->nodes_count <= SPN_NODES && n->next > 0;
#endif
    for (size_t i = 0; ok && i < n->param_count; i++) {
        Spn_Adam *a = &self->adam[i];
        ok = fscanf(f, " p %" SCNu32 " %a %a %a %a %a %a %a", &n->ids[i],
                &n->p[i], &n->initial[i][0], &n->initial[i][1], &a->first,
                &a->second, &a->beta1, &a->beta2) == 8
                && isfinite(a->first) && isfinite(a->second)
                && a->beta1 >= 0 && a->beta1 <= 1
                && a->beta2 >= 0 && a->beta2 <= 1;
    }
    for (size_t i = 0; ok && i < n->nodes_count; i++) {
        Spn_Node *v = &n->nodes[i];
        ok = fscanf(f, " n %" SCNu32 " %" SCNu32 " %" SCNu32 " %" SCNu32,
                &v->id, &v->a, &v->b, &v->c) == 4;
    }

    ok = ok && fscanf(f, " o %" SCNu32 " %" SCNu32 " %" SCNu32,
            &n->outputs[0], &n->outputs[1], &n->outputs[2]) == 3;
    int closed = fclose(f);
    return ok && closed == 0 && spn_prepare(n, SPN_PARAMS);
}
