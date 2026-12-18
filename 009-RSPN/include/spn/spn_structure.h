/** @file spn_structure.h @brief Transactional local graph mutations. */
#ifndef SPN_STRUCTURE_H
#define SPN_STRUCTURE_H

#include "spn/spn_optimizer.h"

typedef enum {
    SPN_ADD_INPUT, SPN_ADD_NODE, SPN_REWIRE, SPN_REMOVE_NODE,
    SPN_REMOVE_PARAMETER, SPN_SHARE_NODE, SPN_SHARE_PARAMETER,
    SPN_SPLIT_PARAMETER, SPN_CLEAN, SPN_ADD_DELAY, SPN_DROP_DELAY, SPN_MUTATIONS
} Spn_Mutation;

typedef struct {
    Spn_Mutation kind;
    Spn_Id source, target, replacement;
    bool neutral;
} Spn_Edit;

/** @brief Mutate a private copy and validate before making it available. */
bool spn_mutate(Spn_Optimizer *self, Spn_Mutation kind, uint64_t *rng,
        size_t limit, bool guided, Spn_Edit *edit);

const char *spn_mutation_name(Spn_Mutation kind);

#endif
