/** @file main.c @brief Deterministic FMA graph and dataset verification. */
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>

#include "fma/fma_optimizer.h"
#include "spn/spn_structure.h"
#include "spn/spn_r1.h"
#include "nn/detail/adam.h"
#include "nn/detail/dense.h"
#include "unit/unit.h"

static const float x[NN_INPUT_COUNT] = {0.4f, -0.75f, 1.25f, 0.6f};


static bool forward(char *error, size_t error_size) {
    const Fma_Node nodes[] = {{FMA_N + 1, FMA_N + 1, FMA_P}, {0, 1, 2}};
    const float initial[][2] = {{0, 0}};
    const Fma_Graph graph = {.nodes = nodes, .initial = initial,
        .node_count = 2, .param_count = 1, .outputs = {FMA_N, FMA_N + 1, 3}};
    uint8_t order[2], slot[2];
    Fma_Plan plan = {.order = order, .slot = slot};
    float p[] = {0.25f};
    float logits[NN_CLASSES];
    TEST_ASSERT(fma_prepare(&graph, &plan), "Forward references form a DAG");
    TEST_ASSERT(order[0] == 1 && order[1] == 0, "Topological execution order");
    TEST_ASSERT(plan.slots == 2 && plan.features == 15 && plan.depth == 2
            && plan.parameter_uses == 1, "Graph counts and lifetime");
    fma_logits(&graph, &plan, x, p, logits);
    float h = fmaf(x[0], x[1], x[2]);
    TEST_ASSERT(logits[0] == fmaf(h, h, p[0]) && logits[1] == h
            && logits[2] == x[3], "Repeated node and direct input outputs");
    return true;
}


static bool reject_invalid(char *error, size_t error_size) {
    Fma_Node nodes[] = {{FMA_N + 1, 0, 1}, {FMA_N, 0, 1}};
    const Fma_Graph graph = {.nodes = nodes, .node_count = 2,
        .outputs = {FMA_N, 0, 1}};
    uint8_t order[2], slot[2];
    Fma_Plan plan = {.order = order, .slot = slot};

    TEST_ASSERT(!fma_prepare(&graph, &plan), "Cycle rejected");
    nodes[1].a = UINT8_MAX;
    TEST_ASSERT(!fma_prepare(&graph, &plan), "Out of range node rejected");
    nodes[1].a = FMA_C;
    TEST_ASSERT(!fma_prepare(&graph, &plan), "Missing constant rejected");
    nodes[1].a = FMA_P;
    TEST_ASSERT(!fma_prepare(&graph, &plan), "Missing parameter rejected");
    return true;
}


static bool fused_rounding(char *error, size_t error_size) {
    const Fma_Node node = {0, 1, 2};
    const Fma_Graph graph = {.nodes = &node, .node_count = 1,
        .outputs = {FMA_N, 0, 1}};
    uint8_t order[1], slot[1];
    Fma_Plan plan = {.order = order, .slot = slot};
    const float input[NN_INPUT_COUNT] = {1 + 0x1p-23f, 1 - 0x1p-23f, -1, 0};
    volatile float rounded_product = input[0] * input[1];
    float logits[NN_CLASSES];
    TEST_ASSERT(fma_prepare(&graph, &plan), "Valid single-node graph");
    fma_logits(&graph, &plan, input, NULL, logits);
    TEST_ASSERT(logits[0] == -0x1p-46f && rounded_product + input[2] == 0,
            "The graph uses single-rounding fused multiply-add");
    return true;
}


static double fp64_forward(const Fma_Graph *graph, const Fma_Plan *plan,
        const double *params) {
    double values[FMA_VALUES] = {0};

    for (size_t i = 0; i < NN_INPUT_COUNT; i++) {
        values[i] = x[i];
    }

    for (size_t i = 0; i < graph->param_count; i++) {
        values[FMA_P + i] = params[i];
    }

    for (size_t i = 0; i < graph->const_count; i++) {
        values[FMA_C + i] = graph->constants[i];
    }

    for (size_t j = 0; j < graph->node_count; j++) {
        size_t i = plan->order[j];
        Fma_Node n = graph->nodes[i];
        values[FMA_N + i] = fma(values[n.a], values[n.b], values[n.c]);
    }

    double true_logit = values[graph->outputs[1]];
    double sum = 0.0;

    for (size_t i = 0; i < NN_CLASSES; i++) {
        sum += exp(values[graph->outputs[i]] - true_logit);
    }

    return log(sum);
}


static bool grid(char *error, size_t error_size) {
    size_t primary = 0;
    const float target[NN_CLASSES] = {0, 1, 0};

    for (size_t i = 0; i < fma_candidate_count; i++) {
        const Fma_Candidate *model = &fma_candidates[i];
        const Fma_Graph *graph = &model->graph;
        uint8_t order[FMA_NODES], slots[FMA_NODES];
        Fma_Plan plan = {.order = order, .slot = slots};
        float p[FMA_PARAMETERS], gradient[FMA_PARAMETERS] = {0};
        double reference[FMA_PARAMETERS];
        float values[FMA_NODES], interpreted[NN_CLASSES], full[NN_CLASSES];
        float static_logits[NN_CLASSES], delta[NN_CLASSES];
        TEST_ASSERT_MSG(fma_prepare(graph, &plan), "Invalid graph %s",
                model->name);
        TEST_ASSERT(plan.features == model->mask, "Every input reaches output");
        TEST_ASSERT(plan.slots <= graph->node_count, "Valid peak workspace");
        primary += model->base[0] == '\0';
        fma_initialize(graph, p, 43);
        fma_logits(graph, &plan, x, p, interpreted);
        fma_trace(graph, &plan, x, p, values, full);
        model->direct(x, p, static_logits);
        TEST_ASSERT(memcmp(interpreted, full, sizeof(full)) == 0,
                "Live-slot and full trace must agree");
        TEST_ASSERT(nn_argmax(interpreted) == nn_argmax(static_logits),
                "Direct and interpreted predictions must agree");

        for (size_t j = 0; j < NN_CLASSES; j++) {
            TEST_ASSERT(fabsf(interpreted[j] - static_logits[j]) < 2e-6f,
                    "Direct and interpreted logits must agree");
        }

        nn_loss(full, target, delta);
        fma_backward(graph, &plan, x, p, values, delta, gradient, NULL);

        for (size_t j = 0; j < graph->param_count; j++) {
            reference[j] = p[j];
        }

        for (size_t j = 0; j < graph->param_count; j++) {
            const double step = 1e-4;
            reference[j] = p[j] + step;
            double plus = fp64_forward(graph, &plan, reference);
            reference[j] = p[j] - step;
            double minus = fp64_forward(graph, &plan, reference);
            reference[j] = p[j];
            double expected = (plus - minus) / (2 * step);
            double epsilon = 2e-6 + 2e-4 * fabs(expected);
            TEST_ASSERT_MSG(fabs(gradient[j] - expected) <= epsilon,
                    "%s p%zu gradient %.8g vs %.8g", model->name, j,
                    gradient[j], expected);
        }
    }

    TEST_ASSERT(primary == 350, "The announced FMA grid has 350 graphs");
    return true;
}


/** @brief Train a small candidate for a repeatable, short acceptance check. */
static void learning(const Fma_Candidate *candidate, Dataset *data, float *p) {
    const Fma_Graph *graph = &candidate->graph;
    uint8_t order[FMA_NODES], slots[FMA_NODES];
    Fma_Plan plan = {.order = order, .slot = slots};
    float first[FMA_PARAMETERS] = {0}, second[FMA_PARAMETERS] = {0};
    float fp = 1, sp = 1;
    fma_prepare(graph, &plan);
    fma_initialize(graph, p, 42);

    for (size_t epoch = 0; epoch < 3; epoch++) {
        dataset_shuffle(data);

        for (size_t offset = 0; offset < IRIS_TRAIN_COUNT;) {
            size_t count = IRIS_TRAIN_COUNT - offset;
            float gradient[FMA_PARAMETERS] = {0};
            count = count > 16 ? 16 : count;

            for (size_t i = 0; i < count; i++) {
                const Dataset_Record *record = dataset_record(data);
                float values[FMA_NODES], logits[NN_CLASSES], delta[NN_CLASSES];
                fma_trace(graph, &plan, record->X, p, values, logits);
                nn_loss(logits, record->Y, delta);
                fma_backward(graph, &plan, record->X, p, values, delta,
                        gradient, NULL);
            }

            NN_AdamStep step = nn_adam_step(&fp, &sp, count, 0.001f);
            nn_adam_update(graph->param_count, p, first, second, gradient,
                    step);
            offset += count;
        }
    }
}


static bool reproduce(char *error, size_t error_size) {
    Dataset a, b;
    TEST_ASSERT(dataset_load(&a, IRIS_DEFAULT_PATH, 51, 123), "Load Iris");
    TEST_ASSERT(dataset_load(&b, IRIS_DEFAULT_PATH, 51, 123), "Reload Iris");
    TEST_ASSERT(memcmp(a.records, b.records, sizeof(a.records)) == 0
            && memcmp(a.source_row, b.source_row, sizeof(a.source_row)) == 0,
            "The seed must reproduce data separation and normalization");

    for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
        double sum = 0;

        for (size_t i = 0; i < IRIS_TRAIN_COUNT; i++) {
            sum += a.records[i].X[j];
        }

        TEST_ASSERT(fabs(sum / IRIS_TRAIN_COUNT) < 1e-6,
                "Normalization uses training records");
    }

    float p[FMA_PARAMETERS], q[FMA_PARAMETERS];
    const Fma_Candidate *model = &fma_candidates[2];
    learning(model, &a, p);
    learning(model, &b, q);
    TEST_ASSERT(memcmp(p, q, model->graph.param_count * sizeof(float)) == 0,
            "The seed must reproduce trained parameters");
    return true;
}


static bool structure(char *error, size_t error_size) {
    Spn_Optimizer initial;
    TEST_ASSERT(spn_init(&initial, false, 42), "Initial bias graph");
    TEST_ASSERT(initial.network.param_count == 2
            && initial.network.nodes_count == 0, "Minimal graph");
    Spn_Optimizer a = initial, b = initial;
    uint64_t ra = 42, rb = 42;
    Spn_Edit ea, eb;
    TEST_ASSERT(spn_mutate(&a, SPN_ADD_INPUT, &ra, 32, true, &ea)
            && spn_mutate(&b, SPN_ADD_INPUT, &rb, 32, true, &eb),
            "Neutral addition");
    TEST_ASSERT(memcmp(&a, &b, sizeof(a)) == 0 && ra == rb,
            "Deterministic mutation");
    float x[NN_INPUT_COUNT] = {1, 2, 3, 4};
    float logits[NN_CLASSES], original[NN_CLASSES];
    spn_logits(&a.network, x, logits);
    spn_logits(&initial.network, x, original);
    TEST_ASSERT(memcmp(logits, original, sizeof(logits)) == 0,
            "Neutral function");
    Fma_Graph graph = spn_graph(&a.network);
    Fma_Plan plan = spn_plan(&a.network);
    float values[SPN_NODES], gradient[SPN_PARAMS] = {0};
    float delta[NN_CLASSES] = {1, 1, 0};
    fma_trace(&graph, &plan, x, a.network.p, values, logits);
    fma_backward(&graph, &plan, x, a.network.p, values, delta, gradient, NULL);
    TEST_ASSERT(gradient[2] != 0, "New gate can learn");
    Spn_Optimizer before = a;
    TEST_ASSERT(!spn_mutate(&a, SPN_ADD_NODE, &ra, 2, true, &ea)
            && memcmp(&a, &before, sizeof(a)) == 0, "Rejected rollback");
    Spn_Optimizer bad = a;
    bad.network.nodes[0].a = bad.network.nodes[0].id;
    TEST_ASSERT(!spn_prepare(&bad.network, 32), "Cycle rejected");
    bad = a;
    bad.network.nodes[0].a = SPN_NODE + 9999;
    TEST_ASSERT(!spn_prepare(&bad.network, 32), "Invalid stable reference");
    Dataset data;
    TEST_ASSERT(dataset_load(&data, IRIS_DEFAULT_PATH, 51, 123), "Load");
    Spn_Cost cost = {0};
    TEST_ASSERT(spn_epoch(&a, &data, &cost, 1)
            && cost.samples == 90 && cost.updates == 6, "Accounting");
    TEST_ASSERT(a.network.p[2] != 0 && a.adam[2].beta1 < 1,
            "Gate learned");
    Spn_Id stable = a.network.ids[2];
    Spn_Adam moment = a.adam[2];
    float weight = a.network.p[2];
    Spn_Id dead = spn_parameter(&a.network, 1, 0, 0);
    TEST_ASSERT(dead && spn_compact(&a, 32)
            && spn_parameter_index(&a.network, dead) == SIZE_MAX,
            "Dead parameter removed");
    size_t live = spn_parameter_index(&a.network, stable);
    TEST_ASSERT(live != SIZE_MAX && a.network.p[live] == weight
            && memcmp(&a.adam[live], &moment, sizeof(moment)) == 0,
            "Stable parameter keeps Adam state through compaction");
    TEST_ASSERT(spn_save(&a, ".cache/spn-test.graph"), "Save snapshot");
    TEST_ASSERT(spn_load(&b, ".cache/spn-test.graph"), "Load snapshot");
    spn_logits(&a.network, x, logits);
    spn_logits(&b.network, x, original);
    TEST_ASSERT(memcmp(logits, original, sizeof(logits)) == 0
            && memcmp(a.adam, b.adam, a.network.param_count*sizeof(Spn_Adam))
                    == 0, "Snapshot state");
    return true;
}


static bool operations(char *error, size_t error_size) {
    Spn_Optimizer start;
    TEST_ASSERT(spn_init(&start, true, 42), "Affine initial state");
    Spn_Network *n = &start.network;
    Spn_Id old = n->outputs[0];
    n->outputs[0] = spn_node(n, SPN_ONE, old, SPN_ZERO);
    Spn_Id shared = n->ids[0];
    n->outputs[1] = spn_node(n, shared, SPN_ONE, n->outputs[1]);
    TEST_ASSERT(spn_prepare(n, 32), "Prepare shared identity");
    for (size_t op = 0; op < SPN_MUTATIONS; op++) {
        uint64_t rng = 74;
        bool found = false;
        for (size_t attempt = 0; attempt < 500 && !found; attempt++) {
            Spn_Optimizer candidate = start;
            Spn_Edit edit;
            found = spn_mutate(&candidate, (Spn_Mutation)op, &rng, 32,
                    true, &edit);
            if (found) {
                TEST_ASSERT(spn_prepare(&candidate.network, 32),
                        "Valid mutation plan");
            }
        }
        TEST_ASSERT_MSG(found, "Operation %zu never generated", op);
    }
    return true;
}


static bool r1_phases(char *error, size_t error_size) {
    R1_State fixed = {.mode=R1_PHASED};
    for (size_t cp = 1; cp < 15; cp++) {
        TEST_ASSERT(r1_advance(&fixed, cp, true) == R1_GROW,
                "Fixed growth cannot stop early");
    }
    TEST_ASSERT(r1_advance(&fixed, 15, true) == R1_STABILIZE,
            "Fixed stabilization");
    for (size_t cp = 16; cp < 19; cp++) {
        TEST_ASSERT(r1_advance(&fixed, cp, true) == R1_STABILIZE,
                "Four stable intervals");
    }
    TEST_ASSERT(r1_advance(&fixed, 19, true) == R1_COMPRESS,
            "Fixed compression");
    R1_State late = {.mode=R1_PHASED};
    TEST_ASSERT(r1_advance(&late, 15, false) == R1_GROW
            && r1_advance(&late, 21, true) == R1_FIXED,
            "Late growth cannot enable compression");
    R1_State adapt = {.mode=R1_ADAPTIVE};
    TEST_ASSERT(r1_advance(&adapt, 1, true) == R1_GROW
            && r1_advance(&adapt, 2, false) == R1_GROW
            && r1_advance(&adapt, 3, true) == R1_GROW
            && r1_advance(&adapt, 4, true) == R1_STABILIZE
            && r1_advance(&adapt, 8, false) == R1_FIXED,
            "Consecutive gate and failed stabilization");
    for (int i = 0; i < SPN_MUTATIONS; i++) {
        TEST_ASSERT(!r1_operation(R1_STABILIZE, (Spn_Mutation)i)
                && !r1_operation(R1_FIXED, (Spn_Mutation)i),
                "Fixed topology");
    }
    TEST_ASSERT(r1_operation(R1_GROW, SPN_ADD_NODE)
            && !r1_operation(R1_GROW, SPN_REMOVE_PARAMETER)
            && r1_operation(R1_COMPRESS, SPN_SHARE_PARAMETER)
            && !r1_operation(R1_COMPRESS, SPN_SPLIT_PARAMETER),
            "Phase whitelist");
    return true;
}


static bool r1_compression(char *error, size_t error_size) {
    R1_Quality anchor = {10, 9, 200, 15, 29, .20};
    R1_Quality q = {8, 8, 190, 15, 28, .21};
    TEST_ASSERT(r1_reduction(q, anchor, anchor, .02, true),
            "Permitted reduction");
    q.correct = 27;
    TEST_ASSERT(!r1_reduction(q, anchor, anchor, .02, true),
            "Anchor accuracy");
    q.correct = 28;
    q.mask = 7;
    TEST_ASSERT(!r1_reduction(q, anchor, anchor, .02, true)
            && r1_reduction(q, anchor, anchor, .02, false), "Feature mask");
    q.mask = 15;
    q.loss = .221;
    TEST_ASSERT(!r1_reduction(q, anchor, anchor, .02, true), "Anchor loss");
    q.loss = .20;
    q.nodes = 10;
    TEST_ASSERT(!r1_reduction(q, anchor, anchor, .02, true),
            "No cost exchange");
    TEST_ASSERT(!r1_reduction(anchor, anchor, anchor, .02, true),
            "Equal cost");
    q.nodes = 8;
    q.loss = NAN;
    TEST_ASSERT(!r1_reduction(q, anchor, anchor, .02, true), "Nonfinite");
    TEST_ASSERT(r1_budget(179100,11940,10)
            && !r1_budget(179101,11940,10)
            && !r1_budget(179100,11941,10), "Global budget");
    return true;
}


static bool r1_failure(char *error, size_t error_size) {
    Spn_Optimizer original;
    Dataset data;
    TEST_ASSERT(spn_init(&original,false,42)
            && dataset_load(&data,IRIS_DEFAULT_PATH,51,123), "Fixture");
    Spn_Optimizer saved = original;
    Spn_Optimizer candidate = original;
    candidate.network.p[0] = NAN;
    Spn_Cost cost = {0};
    TEST_ASSERT(!spn_epoch(&candidate,&data,&cost,1)
            && cost.failure != NULL && cost.samples == 1 && cost.updates == 0,
            "Nonfinite candidate is charged and rejected");
    TEST_ASSERT(memcmp(&saved,&original,sizeof(saved)) == 0,
            "Rejected branch leaves original optimizer unchanged");
    return true;
}


#ifdef SPN_R2
#include "spn/spn_simplify.h"


static void synthetic_data(Dataset *data) {
    *data = (Dataset){0};
    for (size_t i = 0; i < IRIS_COUNT; i++) {
        for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
            data->records[i].X[j] = (float)((int)((i+j)%7)-3)/2;
        }
        data->records[i].Y[i%NN_CLASSES] = 1;
    }
}


static bool r2_rewrites(char *error, size_t error_size) {
    Dataset data;
    synthetic_data(&data);
    Spn_Optimizer s;
    TEST_ASSERT(spn_init(&s,false,42),"Initial graph");
    Spn_Network *n = &s.network;
    Spn_Id p = n->ids[0], q = n->ids[1];
    // Independent zero parameters retain their identities and Adam states.
    s.adam[0] = (Spn_Adam){.first=.2f,.second=.3f,.beta1=.7f,.beta2=.8f};
    Spn_Adam first = s.adam[0];
    Spn_Id common = spn_node(n,p,2,q);
    Spn_Id duplicated = spn_node(n,p,2,q);
    Spn_Id dead_path = spn_node(n,SPN_ZERO,0,common);
    Spn_Id identity = spn_node(n,SPN_ONE,dead_path,SPN_ZERO);
    Spn_Id folded = spn_node(n,SPN_ONE,SPN_ONE,SPN_ONE);
    n->outputs[0] = spn_node(n,folded,identity,p);
    n->outputs[1] = duplicated;
    TEST_ASSERT(spn_prepare(n,32),"Synthetic prepared graph");
    Spn_Optimizer raw_saved=s;
    TEST_ASSERT(!spn_simplify(&s,&data,1).accepted
            && !memcmp(&s,&raw_saved,sizeof(s)),"Raw limit before rewrite");
    const Spn_Sensitivity raw = spn_sensitivity(n,data.records,90,true);
    TEST_ASSERT(n->plan.features==5 && raw.mask==0,"Zero gate mask");
    Spn_Simplify_Report report = spn_simplify(&s,&data,32);
    TEST_ASSERT(report.accepted && report.count==4
            && n->nodes_count==2 && n->param_count==2,
            "Zero, identity, constant fold and duplicate");
    TEST_ASSERT(n->plan.features==4 && n->ids[0]==p && n->ids[1]==q
            && !memcmp(&first,&s.adam[0],sizeof(first)),
            "Dead path removed and independent Adam states preserved");
    float constant;
    TEST_ASSERT(spn_constant_value(n,n->nodes[n->nodes_count-1].a,&constant)
            && constant==2,"Constant beyond the original pool");
    Spn_Optimizer saved = s;
    TEST_ASSERT(spn_simplify(&s,&data,32).count==0
            && !memcmp(&saved,&s,sizeof(s)),"Fixed point");
    Fma_Graph g = spn_graph(n);
    Fma_Plan plan = spn_plan(n);
    float values[SPN_NODES], logits[NN_CLASSES], gradient[SPN_PARAMS]={0};
    float x[NN_INPUT_COUNT]={1,2,3,4}, delta[NN_CLASSES]={1,0,0};
    fma_trace(&g,&plan,x,n->p,values,logits);
    fma_backward(&g,&plan,x,n->p,values,delta,gradient,NULL);
    double reference = 2.0*x[2]+1.0;
    TEST_ASSERT(fabs((double)gradient[0]-reference)<1e-6
            && fabs((double)gradient[1]-2.0)<1e-6,
            "Shared and zero-valued parameter gradients match FP64");
    TEST_ASSERT(spn_save(&s,".cache/r2-unit.graph"),"SPN2 save");
    Spn_Optimizer replay;
    TEST_ASSERT(spn_load(&replay,".cache/r2-unit.graph"),"SPN2 load");
    float replay_logits[NN_CLASSES];
    spn_logits(&replay.network,x,replay_logits);
    TEST_ASSERT(!memcmp(logits,replay_logits,sizeof(logits))
            && !memcmp(s.adam,replay.adam,2*sizeof(Spn_Adam)),
            "Recreated state and constants");
    Dataset iris;
    TEST_ASSERT(dataset_load(&iris,IRIS_DEFAULT_PATH,51,123),"Iris");
    Spn_Cost work={0};
    TEST_ASSERT(spn_epoch(&s,&iris,&work,1) && work.updates==6
            && s.network.p[0]!=0,"Train through simplified shared graph");
    return true;
}


static bool r2_sensitivity_cases(char *error, size_t error_size) {
    Dataset data;
    synthetic_data(&data);
    // Shared logit shift is ineffective even when all outputs use x0.
    Fma_Node node = {0,FMA_C+1,FMA_C};
    const float constants[] = {0,1};
    Fma_Graph g = {.nodes=&node,.constants=constants,
        .outputs={FMA_N,FMA_N,FMA_N},.node_count=1,.const_count=2};
    uint8_t order[FMA_NODES],slot[FMA_NODES];
    Fma_Plan plan = {.order=order,.slot=slot};
    float parameters[FMA_PARAMETERS]={0};
    TEST_ASSERT(fma_prepare(&g,&plan),"Generic shared shift");
    TEST_ASSERT(spn_sensitivity_graph(&g,&plan,parameters,data.records,90,
            true).mask==0,"Common shift vanishes in contrasts");
    Spn_Optimizer s;
    TEST_ASSERT(spn_init(&s,false,42),"Graph");
    Spn_Network *n = &s.network;
    Spn_Id square = spn_node(n,0,0,SPN_ZERO);
    n->outputs[0] = spn_node(n,SPN_MINUS_ONE,square,square);
    TEST_ASSERT(spn_compact(&s,32),"Cancellation");
    TEST_ASSERT(n->plan.features==1
            && spn_sensitivity(n,data.records,90,true).mask==0,
            "Cancellation with repeated operand");
    n->outputs[0] = square;
    TEST_ASSERT(spn_compact(&s,32),"Nonlinear square");
    Spn_Optimizer saved=s;
    Dataset original=data;
    Spn_Sensitivity m=spn_sensitivity(n,data.records,90,true);
    TEST_ASSERT(m.mask==1 && fabs(m.maximum[0]-3)<1e-6
            && fabs(m.maximum[0]-m.perturbation[0])<1e-4,
            "Analytical and central gradient of square");
    Dataset_Record zero={0};
    TEST_ASSERT(spn_sensitivity(n,&zero,1,true).mask==0,
            "Derivative zero at a point of nonlinear dependence");
    TEST_ASSERT(!memcmp(&saved,&s,sizeof(s))
            && !memcmp(&original,&data,sizeof(data)),
            "Diagnostic leaves optimizer and data unmodified");
    return true;
}


static bool r2_rollback(char *error, size_t error_size) {
    Dataset data;
    synthetic_data(&data);
    Spn_Optimizer s;
    TEST_ASSERT(spn_init(&s,false,42),"Graph");
    Spn_Network *n=&s.network;
    n->p[0]=FLT_MAX;
    Spn_Id bad=spn_node(n,n->ids[0],0,SPN_ZERO);
    n->outputs[0]=spn_node(n,SPN_ZERO,bad,SPN_ZERO);
    TEST_ASSERT(spn_prepare(n,32),"Finite parameters, possibly nonfinite path");
    Spn_Optimizer saved=s;
    Spn_Simplify_Report report=spn_simplify(&s,&data,32);
    TEST_ASSERT(!report.accepted && !memcmp(&s,&saved,sizeof(s)),
            "Nonfinite rewrite rolls back all state");
    return true;
}
#endif


int main(void) {
    const TestCase cases[] = {
        {"DAG forward, direct inputs and operand counts", forward},
        {"Cycle and invalid operand rejection", reject_invalid},
        {"Fused versus separately rounded results", fused_rounding},
        {"Direct inference and all compact gradients vs FP64", grid},
        {"Seeded dataset and training reproducibility", reproduce},
        {"SPN identity, rollback, persistence and work", structure},
        {"SPN all local mutation families", operations},
        {"R1 deterministic phases and operations", r1_phases},
        {"R1 compression gates and global budget", r1_compression},
        {"R1 numerical failure and private snapshot", r1_failure}
#ifdef SPN_R2
        ,{"R2 exact rewrites, states and SPN2 persistence", r2_rewrites}
        ,{"R2 contrast sensitivity and cancellation", r2_sensitivity_cases}
        ,{"R2 unsafe equivalence rollback", r2_rollback}
#endif
    };
    const TestSuite suite = {"FMA", cases, sizeof(cases) / sizeof(cases[0])};
    size_t passed = 0;
    size_t failed = 0;
    test_run_suite(&suite, &passed, &failed);
    printf("%zu passed, %zu failed\n", passed, failed);
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
