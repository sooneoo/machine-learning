/** @file main.c @brief Single runner for the fixed configuration plan. */
#include <inttypes.h>
#include <math.h>
#include "nn/detail/dense.h"
#include <stdlib.h>
#include <string.h>

#include "benchmark/ff_grid.h"
#include "benchmark/models.h"
#include "spn/spn_benchmark.h"
#include "spn/spn_r1.h"

typedef bool (*Reference_Run)(const Condition *, uint64_t, Dataset *);

typedef struct {
    Reference_Run run;
    size_t width, depth;
} Reference;

#define REFERENCE(w, d) {run_ff_##w##_##d, w, d},
static const Reference references[] = {FF_GRID(REFERENCE)};
enum { ORIGINALS = sizeof(references) / sizeof(references[0]) };


/** @brief Enumerate the reduced and two-logit references deterministically. */
static bool control_at(size_t index, unsigned int *mask, size_t *width,
        size_t *heads) {
    for (*mask = 1; *mask <= 15; (*mask)++) {
        for (*width = 1; *width <= 3; (*width)++) {
            for (*heads = 2; *heads <= 3; (*heads)++) {
                if (*mask == 15 && *heads == 3) {
                    continue;
                }

                if (index-- == 0) {
                    return true;
                }
            }
        }
    }

    return false;
}


static size_t input_count(unsigned int mask) {
    size_t result = 0;

    for (size_t j = 0; j < NN_INPUT_COUNT; j++) {
        result += (mask >> j) & 1u;
    }

    return result;
}


static void list_plan(void) {
    puts("kind,index,name,family,mask,heads,width,depth,base,parameters");

    for (size_t i = 0; i < ORIGINALS; i++) {
        size_t w = references[i].width;
        size_t d = references[i].depth;
        size_t count = d * (2 * w * w + w) + 8 * w + NN_CLASSES;
        printf("reference,%zu,ff-%zu-%zu,ffn,15,3,%zu,%zu,,%zu\n", i, w, d,
                w, d, count);
    }

    for (size_t i = 0;; i++) {
        unsigned int mask;
        size_t w;
        size_t heads;

        if (!control_at(i, &mask, &w, &heads)) {
            break;
        }

        size_t count = (input_count(mask) + 1) * w + (w + 1) * heads;
        printf("control,%zu,ff-control-%u-%zu-%zu,ffn,%u,%zu,%zu,0,,%zu\n",
                i, mask, w, heads, mask, heads, w, count);
    }

    for (size_t i = 0; i < fma_candidate_count; i++) {
        const Fma_Candidate *model = &fma_candidates[i];
        printf("graph,%zu,%s,%s,%u,%u,,,%s,%u\n", i, model->name,
                model->family, model->mask, model->heads, model->base,
                model->graph.param_count);
    }
}


static bool number(const char *text, uint64_t limit, uint64_t *value) {
    char *end;

    if (*text < '0' || *text > '9') {
        return false;
    }

    *value = strtoumax(text, &end, 10);
    return *end == '\0' && *value <= limit;
}


static bool recurrence_report(const char *path, Dataset *data) {
    Spn_Optimizer model;
    if (!spn_load(&model,path)) return false;
    Spn_Network *n=&model.network;
    bool reach[SPN_NODES][SPN_NODES]={{0}};
    for (size_t i=0;i<n->nodes_count;i++) {
        Fma_Node v=n->packed[i];
        uint8_t refs[]={v.a,v.b,v.c};
        for (size_t k=0;k<3;k++) if (refs[k]>=FMA_N)
            reach[refs[k]-FMA_N][i]=true;
    }
    for (size_t k=0;k<n->nodes_count;k++)
        for (size_t i=0;i<n->nodes_count;i++)
            for (size_t j=0;j<n->nodes_count;j++)
                reach[i][j]|=reach[i][k] && reach[k][j];
    size_t scc=0, loops=0, edges=0;
    Spn_Network muted=*n, all=*n, one=*n;
    one.steps=1;
    for (size_t i=0;i<n->nodes_count;i++) {
        bool first=reach[i][i];
        for (size_t j=0;j<i;j++) if (reach[i][j]&&reach[j][i]) first=false;
        scc+=first;
        Fma_Node v=n->packed[i];
        uint8_t refs[]={v.a,v.b,v.c};
        uint8_t *m[]={&muted.packed[i].a,&muted.packed[i].b,&muted.packed[i].c};
        uint8_t *a[]={&all.packed[i].a,&all.packed[i].b,&all.packed[i].c};
        for (size_t k=0;k<3;k++) if (n->delay[i]&(1u<<k)) {
            *a[k]=n->output_codes[2];
            all.delay[i]&=~(1u<<k);
            size_t j=refs[k]-FMA_N;
            if (reach[i][j]) {
                *m[k]=n->output_codes[2];
                muted.delay[i]&=~(1u<<k);
                edges++;
                loops+=i==j;
            }
        }
    }
    printf("cycle,%zu,%zu,%zu\n",scc,loops,edges);
    Spn_Network *variants[]={&muted,&all,&one};
    for (size_t v=0;v<3;v++) for (size_t split=0;split<2;split++) {
        size_t start=split?90:0,count=split?30:90, changed=0, correct=0;
        double gap=0, maximum=0, ce=0, original=0;
        for (size_t i=start;i<start+count;i++) {
            const Dataset_Record *row=&data->records[i];
            float a[3],b[3],delta[3];
            spn_logits(n,row->X,a);
            spn_logits(variants[v],row->X,b);
            original+=nn_loss(a,row->Y,delta);
            ce+=nn_loss(b,row->Y,delta);
            correct+=nn_argmax(b)==nn_argmax(row->Y);
            changed+=nn_argmax(a)!=nn_argmax(b);
            for (size_t k=0;k<2;k++) {
                gap=fmax(gap,fabs((double)a[k]-a[2]-b[k]+b[2]));
                maximum=fmax(maximum,fabs((double)a[k]-a[2]));
            }
        }
        printf("intervention,%zu,%zu,%.9g,%.9g,%.9g,%zu,%zu,%d\n",
                v,split,original/count,ce/count,gap,correct,changed,
                gap>fmax(1e-6,1e-4*maximum));
    }
    for (size_t split=0;split<2;split++) {
        size_t start=split?90:0,count=split?30:90;
        for (unsigned t=1;t<=n->steps;t++) {
            Spn_Network step=*n;
            step.steps=t;
            double loss=0, maximum=0, change=0;
            size_t correct=0;
            for (size_t row=start;row<start+count;row++) {
                float values[SPN_NODES*8], logits[3],delta[3];
                Fma_Graph graph=spn_graph(&step);
                Fma_Plan plan=spn_plan(&step);
                fma_trace(&graph,&plan,data->records[row].X,step.p,values,logits);
                loss+=nn_loss(logits,data->records[row].Y,delta);
                correct+=nn_argmax(logits)==nn_argmax(data->records[row].Y);
                size_t last=step.delayed?(t-1)*step.nodes_count:0;
                for (size_t j=0;j<step.nodes_count;j++) {
                    double value=values[last+j];
                    maximum=fmax(maximum,fabs(value));
                    double old=t>1?(step.delayed?values[last-step.nodes_count+j]:value):0;
                    change+=pow(value-old,2);
                }
            }
            printf("state,%zu,%u,%.9g,%zu,%.9g,%.9g\n",split,t,
                    loss/count,correct,maximum,sqrt(change/count));
        }
    }
    return true;
}


int main(int argc, char **argv) {
    if (argc==5 && strcmp(argv[1],"--recurrence")==0) {
        uint64_t split;
        Dataset data;
        return number(argv[3],53,&split) && split>=51
                && dataset_load(&data,argv[4],split,BENCH_SHUFFLE_SEED)
                && recurrence_report(argv[2],&data) ? EXIT_SUCCESS:EXIT_FAILURE;
    }
#ifdef SPN_R2
    if (argc == 8 && strcmp(argv[1], "--r2") == 0) {
        uint64_t seed, split, limit;
        if (!number(argv[3], 46, &seed) || seed < 42
                || !number(argv[4], 53, &split) || split < 51
                || !number(argv[7], 32, &limit) || limit < 2) {
            return EXIT_FAILURE;
        }
        Dataset data;
        if (!dataset_load(&data,argv[5],split,BENCH_SHUFFLE_SEED)) {
            return EXIT_FAILURE;
        }
        bool recursive = argv[2][0]=='T' && argv[2][1]>='1' && argv[2][1]<='8' && argv[2][2]==0;
        bool cleanup = recursive || strcmp(argv[2],"A")==0 || strcmp(argv[2],"AS")==0
                || strcmp(argv[2],"reduced")==0;
        bool functional = recursive || strcmp(argv[2],"S")==0 || strcmp(argv[2],"AS")==0;
        if (!cleanup && !functional && strcmp(argv[2],"instrumented")!=0) {
            return EXIT_FAILURE;
        }
        R2_Context context = {.simplify=cleanup,.functional=functional};
        R1_Config config = {.mode=R1_NO_STABILIZE,.seed=seed,
            .limit=limit,.tolerance=.02,.directory=argv[6],
            .require_full=strcmp(argv[2],"reduced")!=0,.r2=&context,
            .recurrence=recursive,.steps=recursive ? (unsigned)(argv[2][1]-'0') : 1};
        return spn_r1_search(&config,&data) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 6 && strcmp(argv[1], "--r2-inspect") == 0) {
        uint64_t split;
        Dataset data;
        if (!number(argv[3],53,&split) || split < 51
                || !dataset_load(&data,argv[4],split,BENCH_SHUFFLE_SEED)) {
            return EXIT_FAILURE;
        }
        return r2_inspect_file(argv[2],argv[5],&data)
                ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 8 && strcmp(argv[1], "--r2-locked") == 0) {
        uint64_t seed, split;
        Dataset data;
        if (!number(argv[4],46,&seed) || seed < 42
                || !number(argv[5],53,&split) || split < 51
                || !dataset_load(&data,argv[6],split,BENCH_SHUFFLE_SEED)) {
            return EXIT_FAILURE;
        }
        R2_Context context = {0};
        R1_Config config = {.mode=R1_NO_STABILIZE,.seed=seed,.limit=32,
            .tolerance=.02,.directory=argv[7],.require_full=false,
            .r2=&context,.locked_original=argv[2],.locked_target=argv[3]};
        return spn_r1_search(&config,&data) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
#endif
    if (argc == 11 && strcmp(argv[1], "--r1") == 0) {
        uint64_t seed, split, limit, full, gradual;
        if (!number(argv[3], 46, &seed) || seed < 42
                || !number(argv[4], 53, &split) || split < 51
                || !number(argv[7], 32, &limit) || limit < 2
                || !number(argv[9], 1, &full)
                || !number(argv[10], 1, &gradual)) {
            return EXIT_FAILURE;
        }
        R1_Mode mode;
        if (strcmp(argv[2], "fixed") == 0) {
            mode = R1_PHASED;
        } else if (strcmp(argv[2], "adaptive") == 0) {
            mode = R1_ADAPTIVE;
        } else if (strcmp(argv[2], "growth") == 0) {
            mode = R1_GROWTH_ONLY;
        } else if (strcmp(argv[2], "no-stabilize") == 0) {
            mode = R1_NO_STABILIZE;
        } else {
            return EXIT_FAILURE;
        }
        char *end;
        double tolerance = strtod(argv[8], &end);
        if (end == argv[8] || *end != 0
                || !(tolerance >= 0 && tolerance <= 1)) {
            return EXIT_FAILURE;
        }
        Dataset data;
        if (!dataset_load(&data, argv[5], split, BENCH_SHUFFLE_SEED)) {
            return EXIT_FAILURE;
        }
        R1_Config config = {.mode = mode, .seed = seed, .limit = limit,
            .tolerance = tolerance, .directory = argv[6],
            .require_full = full != 0, .gradual = gradual != 0};
        return spn_r1_search(&config, &data) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 11 && strcmp(argv[1], "--spn") == 0) {
        uint64_t seed, split, limit, fine;
        if (!number(argv[3], 46, &seed) || seed < 42
                || !number(argv[4], 53, &split) || split < 51
                || !number(argv[7], 32, &limit) || limit < 2
                || !number(argv[8], 40, &fine) || fine == 0) {
            return EXIT_FAILURE;
        }
        Dataset data;
        if (!dataset_load(&data, argv[5], split, BENCH_SHUFFLE_SEED)) {
            return EXIT_FAILURE;
        }
        Spn_Config config = {.mode = argv[2], .seed = seed,
            .directory = argv[6], .limit = limit, .fine = fine,
            .penalty = strtod(argv[9], NULL),
            .affine = strcmp(argv[10], "affine") == 0};
        if (!config.affine && strcmp(argv[10], "bias") != 0) {
            config.locked = argv[10];
        }
        return spn_search(&config, &data) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 5 && strcmp(argv[1], "--evaluate") == 0) {
        uint64_t split;
        Dataset data;
        if (!number(argv[3], 53, &split) || split < 51
                || !dataset_load(&data, argv[4], split, BENCH_SHUFFLE_SEED)) {
            return EXIT_FAILURE;
        }
        return spn_evaluate_file(argv[2], &data) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    if (argc == 2 && strcmp(argv[1], "--list") == 0) {
        list_plan();
        return EXIT_SUCCESS;
    }

    const char *budget = getenv("SPN_REFERENCE_EPOCHS");
    if (budget != NULL) {
        uint64_t epochs;
        if (!number(budget, 5000, &epochs) || epochs == 0) {
            return EXIT_FAILURE;
        }
        benchmark_epochs = (size_t)epochs;
    }
    uint64_t index;
    uint64_t seed;
    uint64_t split;

    if ((argc != 7 && argc != 8) || strcmp(argv[1], "--run") != 0
            || !number(argv[3], 4096, &index) || !number(argv[4], 46, &seed)
            || seed < 42 || !number(argv[5], 53, &split) || split < 51
            || (argc == 8 && strcmp(argv[7], "--test") != 0)) {
        fputs("Usage: fma --list | --run KIND INDEX SEED SPLIT DATA [--test]\n",
                stderr);
        return EXIT_FAILURE;
    }

    Dataset data;

    if (!dataset_load(&data, argv[6], split, BENCH_SHUFFLE_SEED)) {
        puts("failure,0,0,dataset");
        return EXIT_FAILURE;
    }

    const Condition condition = {.validation_only = argc == 7};
    bool ok = false;

    if (strcmp(argv[2], "graph") == 0 && index < fma_candidate_count) {
        ok = run_graph(&condition, &fma_candidates[index], seed, &data);
    } else if (strcmp(argv[2], "reference") == 0 && index < ORIGINALS) {
        ok = references[index].run(&condition, seed, &data);
    } else if (strcmp(argv[2], "control") == 0) {
        unsigned int mask;
        size_t width;
        size_t heads;

        if (control_at(index, &mask, &width, &heads)) {
            ok = run_small_ff(&condition, mask, width, heads, seed, &data);
        }
    }

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
