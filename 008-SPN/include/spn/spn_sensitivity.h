/** @file spn_sensitivity.h @brief Independent logit-contrast diagnostics. */
#ifndef SPN_SENSITIVITY_H
#define SPN_SENSITIVITY_H

#include "spn/spn_network.h"

/** @brief Actual diagnostic passes and estimated node operation counts. */
typedef struct {
    size_t samples, forward, backward, forward_fma, backward_nodes;
    double seconds;
} Spn_Diagnostic_Work;

/** @brief Results for a single immutable set of input records. */
typedef struct {
    double maximum[NN_INPUT_COUNT], rms[NN_INPUT_COUNT];
    double perturbation[NN_INPUT_COUNT], threshold;
    size_t zero_differences[NN_INPUT_COUNT];
    unsigned mask, nonzero;
    bool finite;
    Spn_Diagnostic_Work work;
} Spn_Sensitivity;

/** @brief Measure contrast derivatives through the existing interpreter. */
Spn_Sensitivity spn_sensitivity_graph(const Fma_Graph *graph,
        const Fma_Plan *plan, const float *p, const Dataset_Record *records,
        size_t count, bool perturb);

/** @brief Measure a prepared graph without changing any training state. */
Spn_Sensitivity spn_sensitivity(const Spn_Network *self,
        const Dataset_Record *records, size_t count, bool perturb);

/** @brief Threshold a measured result without new forward/backward passes. */
unsigned spn_sensitivity_mask(const Spn_Sensitivity *s, double absolute,
        double relative);

#endif
