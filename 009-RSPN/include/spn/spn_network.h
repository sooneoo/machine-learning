/** @file spn_network.h @brief Mutable graph with stable IDs and packed plan. */
#ifndef SPN_NETWORK_H
#define SPN_NETWORK_H

#include "fma/fma_network.h"

enum { SPN_NODES = 64, SPN_PARAMS = 32, SPN_DEPTH = 16,
#ifdef SPN_R2
    SPN_CONST = FMA_CONSTANTS
#else
    SPN_CONST = 3
#endif
};
typedef uint32_t Spn_Id;
#define SPN_PARAM UINT32_C(0x40000000)
#define SPN_NODE UINT32_C(0x80000000)
#define SPN_CONSTANT UINT32_C(0xc0000000)
#define SPN_ZERO SPN_CONSTANT
#define SPN_ONE (SPN_CONSTANT + 1)
#define SPN_MINUS_ONE (SPN_CONSTANT + 2)
#define SPN_DELAY UINT32_C(0x20000000)
#define SPN_KIND UINT32_C(0xc0000000)

/** @brief Node references are stable across physical array compaction. */
typedef struct {
    Spn_Id id, a, b, c;
} Spn_Node;

/** @brief Owned topology, parameters and a compact execution image. */
typedef struct {
    Spn_Node nodes[SPN_NODES];
    Spn_Id ids[SPN_PARAMS], outputs[NN_CLASSES], next;
    float p[SPN_PARAMS], initial[SPN_PARAMS][2];
    size_t nodes_count, param_count;
    Fma_Node packed[SPN_NODES];
    uint8_t order[SPN_NODES], slots[SPN_NODES], output_codes[NN_CLASSES];
    float constants[SPN_CONST];
#ifdef SPN_R2
    float extra_constants[SPN_CONST - 3];
    uint8_t extra_defined;
#endif
    uint8_t constant_count;
    uint8_t delay[SPN_NODES], steps, delayed;
    Fma_Plan plan;
} Spn_Network;

#ifdef SPN_R2
/** @brief Resolve a stable immutable constant reference. */
bool spn_constant_value(const Spn_Network *self, Spn_Id id, float *value);

/** @brief Intern a finite immutable value, reusing an unused extra slot. */
bool spn_constant_intern(Spn_Network *self, float value, Spn_Id *id);
#endif

/** @brief Return borrowed views valid for this owner's lifetime. */
Fma_Graph spn_graph(const Spn_Network *self);
Fma_Plan spn_plan(const Spn_Network *self);

/** @brief Find stable ID positions; SIZE_MAX denotes an invalid ID. */
size_t spn_node_index(const Spn_Network *self, Spn_Id id);
size_t spn_parameter_index(const Spn_Network *self, Spn_Id id);

/** @brief Add new stable entries within physical bounds; zero means failure. */
Spn_Id spn_parameter(Spn_Network *self, float value, float center, float span);
Spn_Id spn_node(Spn_Network *self, Spn_Id a, Spn_Id b, Spn_Id c);

/** @brief Rebuild the packed plan after validating the live topology. */
bool spn_prepare(Spn_Network *self, size_t limit);

/** @brief Evaluate a validated prepared graph. */
void spn_logits(const Spn_Network *self, const float *x, float *logits);

/** @brief Logical inference bytes using the 007-FMA accounting method. */
size_t spn_work(const Spn_Network *self);
size_t spn_memory(const Spn_Network *self);

#endif
