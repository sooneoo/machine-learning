/** @file budget.h
 *  @brief Compact parameter layouts for the Iris budget ablation.
 */
#ifndef RRN_BUDGET_H
#define RRN_BUDGET_H

#include "rrn/rrn_optimizer.h"

typedef enum {
    BUDGET_DENSE3, BUDGET_CYCLE3, BUDGET_DIAG3,
    BUDGET_DENSE2, BUDGET_DIAG2, BUDGET_TIED2, BUDGET_FIXED2,
    BUDGET_UPPER2, BUDGET_LOWER2, BUDGET_PROFILES
} Budget_Profile;

/** @brief A live recurrent edge; negative index means a fixed coefficient. */
typedef struct {
    unsigned char row;
    unsigned char column;
    signed char index;
    float scale;
} Budget_Edge;

/** @brief Fixed-size description of a compact, caller-owned parameter array. */
typedef struct {
    size_t states;
    size_t input_count;
    size_t recurrent_parameters;
    size_t edge_count;
    size_t recurrent_offset;
    size_t router_offset;
    size_t parameters;
    unsigned char features[NN_INPUT_COUNT];
    Budget_Edge edges[NN_CLASSES * NN_CLASSES];
} Budget_Layout;

/** @brief Build a layout for a valid profile and a nonzero four-bit mask. */
Budget_Layout budget_layout(Budget_Profile profile, unsigned int features,
        bool adaptive);

/** @brief Initialize parameters in storage of at least layout->parameters. */
void budget_init(const Budget_Layout *layout, float *parameters, uint64_t seed);

/** @brief Evaluate a reset sample with fixed or hard adaptive routing. */
RRN_Result budget_infer(const Budget_Layout *layout, const float *parameters,
        const float input[NN_INPUT_COUNT], size_t steps);

/** @brief Fill a differentiable trace for a validated example and budget. */
void budget_trace(const Budget_Layout *layout, const float *parameters,
        const Dataset_Record *record, size_t steps, RRN_Trace *trace);

/** @brief Accumulate expected-loss BPTT in a separate parameter buffer. */
void budget_gradient(const Budget_Layout *layout, const float *parameters,
        const Dataset_Record *record, size_t steps, const RRN_Trace *trace,
        float *gradient);

#endif
