/** @file main.c
 *  @brief Predeclare the run plan and select a single process-isolated run.
 */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "benchmark/ff_grid.h"
#include "benchmark/budget_plan.h"

typedef bool (*Run)(const Condition *, uint64_t, Dataset *);

typedef struct {
    Condition condition;
    Run run;
} Planned;

#define FF_ROW(w, d) \
    {{"forward", w, d, 0, 0.0f, false, false}, run_ff_##w##_##d},
#define FIXED(name, k) {{name, 0, 0, k, 0.0f, false, false}, run_rrn}
#define ADAPTIVE(k, price) \
    {{"rrn-adaptive", 0, 0, k, price, true, false}, run_rrn}

static const Planned plan[] = {
    FF_GRID(FF_ROW)
    FIXED("rrn-fixed-1", 1),
    FIXED("rrn-fixed-k", 2),
    FIXED("rrn-fixed-k", 4),
    FIXED("rrn-fixed-k", 8),
    ADAPTIVE(4, 0.00f), ADAPTIVE(4, 0.01f), ADAPTIVE(4, 0.05f),
    ADAPTIVE(8, 0.00f), ADAPTIVE(8, 0.01f), ADAPTIVE(8, 0.05f)
};

enum { CONDITIONS = sizeof(plan) / sizeof(plan[0]), SEED_COUNT = 5 };


static void print_condition(size_t index, uint64_t seed) {
    const Condition *condition = &plan[index].condition;
    printf("%zu,%s,", index, condition->name);

    if (condition->steps == 0) {
        printf("%zu,%zu,%" PRIu64 ",,\n", condition->depth,
                condition->width, seed);
    } else {
        printf(",,%" PRIu64 ",%zu,%.2f\n", seed, condition->steps,
                condition->penalty);
    }
}


static void list_plan(void) {
    puts("condition,model,depth,width,seed,max_iterations,lambda_c");

    for (size_t seed = 0; seed < SEED_COUNT; seed++) {
        /* Reverse the run order for alternating seeds. */
        for (size_t i = 0; i < CONDITIONS; i++) {
            size_t index = seed % 2 == 0 ? i : CONDITIONS - 1 - i;
            print_condition(index, 42 + seed);
        }
    }
}


static bool number(const char *text, uint64_t max, uint64_t *value) {
    char *end;

    if (text[0] < '0' || text[0] > '9') {
        return false;
    }

    *value = strtoumax(text, &end, 10);
    return *end == '\0' && *value <= max;
}


/** @brief Dispatch one configured budget run in its own process. */
static int budget_command(int argc, char **argv) {
    uint64_t profile;
    uint64_t features;
    uint64_t seed;
    bool held_out = argc == 8 && strcmp(argv[7], "--test") == 0;

    if ((argc != 7 && !held_out)
            || !number(argv[2], BUDGET_PROFILES - 1, &profile)
            || !number(argv[3], 15, &features) || features == 0
            || !number(argv[5], 46, &seed) || seed < 42) {
        fputs("Usage: rrn --budget-run PROFILE MASK fixed|adaptive SEED PATH "
                "[--test]\n", stderr);
        return EXIT_FAILURE;
    }

    bool adaptive = strcmp(argv[4], "adaptive") == 0;

    if ((!adaptive && strcmp(argv[4], "fixed") != 0)
            || (profile != BUDGET_FIXED2 && features != 15)) {
        return EXIT_FAILURE;
    }

    Dataset data;

    if (!dataset_load(&data, argv[6], BENCH_SPLIT_SEED, BENCH_SHUFFLE_SEED)) {
        puts("failure,0,0,dataset");
        return EXIT_FAILURE;
    }

    return run_budget((Budget_Profile)profile, (unsigned int)features,
            adaptive, held_out, seed, &data) ? EXIT_SUCCESS : EXIT_FAILURE;
}


int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--budget-list") == 0) {
        budget_list();
        return EXIT_SUCCESS;
    }

    if (argc >= 2 && strcmp(argv[1], "--budget-run") == 0) {
        return budget_command(argc, argv);
    }

    if (argc == 2 && strcmp(argv[1], "--list") == 0) {
        list_plan();
        return EXIT_SUCCESS;
    }

    uint64_t index;
    uint64_t seed;

    if ((argc != 4 && argc != 5) || strcmp(argv[1], "--run") != 0
            || !number(argv[2], CONDITIONS - 1, &index)
            || !number(argv[3], 46, &seed) || seed < 42) {
        fprintf(stderr, "Usage: %s --list | --run INDEX SEED [iris.data]\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    Dataset data;
    const char *path = argc == 5 ? argv[4] : IRIS_DEFAULT_PATH;

    if (!dataset_load(&data, path, BENCH_SPLIT_SEED, BENCH_SHUFFLE_SEED)) {
        puts("failure,0,0,dataset");
        fprintf(stderr, "Cannot load Iris from %s\n", path);
        return EXIT_FAILURE;
    }

    const Planned *entry = &plan[index];
    return entry->run(&entry->condition, seed, &data) ? EXIT_SUCCESS
            : EXIT_FAILURE;
}
