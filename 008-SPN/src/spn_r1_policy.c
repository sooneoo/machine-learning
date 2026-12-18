/** @file spn_r1_policy.c */
#include <math.h>
#include "spn/spn_r1.h"


R1_Phase r1_advance(R1_State *state, size_t cp, bool quality) {
    if (state->phase == R1_GROW) {
        state->consecutive = quality ? state->consecutive + 1 : 0;

        if (state->mode == R1_GROWTH_ONLY) {
            return state->phase;
        }

        if (state->mode == R1_ADAPTIVE && !state->late) {
            if (state->consecutive >= 2 && cp <= 20) {
                state->phase = R1_STABILIZE;
                state->stabilize_end = cp + 4;
            } else if (cp >= 21) {
                state->late = true;
                state->phase = R1_FIXED;
            }
        } else if (!state->late && cp == 15) {
            if (quality) {
                state->phase = state->mode == R1_NO_STABILIZE
                        ? R1_COMPRESS : R1_STABILIZE;
                state->stabilize_end = cp + 4;
            } else {
                state->late = true;
            }
        } else if (state->late && cp >= 21) {
            state->phase = R1_FIXED;
        }
    } else if (state->phase == R1_STABILIZE && cp >= state->stabilize_end) {
        state->phase = quality ? R1_COMPRESS : R1_FIXED;
    }

    return state->phase;
}


bool r1_quality(R1_Quality q, bool require_full) {
    return isfinite(q.loss) && q.correct >= 27
            && (!require_full || q.mask == 15);
}


bool r1_admissible(R1_Quality q, R1_Quality anchor, double tolerance,
        bool require_full) {
    return r1_quality(q, require_full) && q.correct + 1 >= anchor.correct
            && q.loss <= anchor.loss + tolerance;
}


double r1_cost(R1_Quality q) {
    return 0.02 * q.parameters / 11.0 + 0.01 * q.nodes / 8.0
            + 0.005 * q.memory / 208.0;
}


bool r1_reduction(R1_Quality q, R1_Quality control, R1_Quality anchor,
        double tolerance, bool require_full) {
    return r1_admissible(q, anchor, tolerance, require_full)
            && q.parameters <= control.parameters && q.nodes <= control.nodes
            && q.memory <= control.memory && r1_cost(q) < r1_cost(control);
}


bool r1_budget(size_t samples, size_t updates, size_t epochs) {
    return samples <= R1_MAX_SAMPLES && updates <= R1_MAX_UPDATES
            && epochs <= (R1_MAX_SAMPLES - samples) / IRIS_TRAIN_COUNT
            && epochs <= (R1_MAX_UPDATES - updates) / 6;
}


bool r1_operation(R1_Phase phase, Spn_Mutation mutation) {
    if (phase == R1_GROW) {
        return mutation == SPN_ADD_INPUT || mutation == SPN_ADD_NODE;
    }

    if (phase == R1_COMPRESS) {
        return mutation == SPN_REWIRE || mutation == SPN_REMOVE_NODE
                || mutation == SPN_REMOVE_PARAMETER
                || mutation == SPN_SHARE_NODE
                || mutation == SPN_SHARE_PARAMETER || mutation == SPN_CLEAN;
    }

    return false;
}
