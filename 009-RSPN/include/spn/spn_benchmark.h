/** @file spn_benchmark.h @brief Search runner and held-out evaluation. */
#ifndef SPN_BENCHMARK_H
#define SPN_BENCHMARK_H

#include "spn/spn_structure.h"

typedef struct {
    const char *mode;
    const char *directory;
    const char *locked;
    size_t limit, fine;
    double penalty;
    uint64_t seed;
    bool affine, test;
} Spn_Config;

/** @brief Run a bounded interpreted experiment in a caller-created directory. */
bool spn_search(const Spn_Config *config, Dataset *data);
bool spn_evaluate_file(const char *path, Dataset *data);

#endif
