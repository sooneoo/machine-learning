/** @file budget_plan.h
 *  @brief Process-isolated parameter-budget runs.
 */
#ifndef RRN_BUDGET_PLAN_H
#define RRN_BUDGET_PLAN_H

#include "benchmark/benchmark.h"
#include "rrn/budget.h"

/** @brief Emit the configured profile, feature mask and seed plan as CSV. */
void budget_list(void);

/** @brief Run a valid profile, feature mask, seed and measurement phase. */
bool run_budget(Budget_Profile profile, unsigned int features, bool adaptive,
        bool held_out, uint64_t seed, Dataset *data);

#endif
