/** @file spn_network.c */
#include <math.h>
#include "spn/spn_network.h"

size_t spn_node_index(const Spn_Network *self, Spn_Id id) {
    for (size_t i = 0; i < self->nodes_count; i++) {
        if (self->nodes[i].id == id) {
            return i;
        }
    }

    return SIZE_MAX;
}


size_t spn_parameter_index(const Spn_Network *self, Spn_Id id) {
    for (size_t i = 0; i < self->param_count; i++) {
        if (self->ids[i] == id) {
            return i;
        }
    }

    return SIZE_MAX;
}


Spn_Id spn_parameter(Spn_Network *self, float value, float center, float span) {
    if (self->param_count == SPN_PARAMS || self->next >= SPN_DELAY) {
        return 0;
    }

    size_t i = self->param_count++;
    self->ids[i] = SPN_PARAM | self->next++;
    self->p[i] = value;
    self->initial[i][0] = center;
    self->initial[i][1] = span;
    return self->ids[i];
}


Spn_Id spn_node(Spn_Network *self, Spn_Id a, Spn_Id b, Spn_Id c) {
    if (self->nodes_count == SPN_NODES || self->next >= SPN_DELAY) {
        return 0;
    }

    Spn_Id id = SPN_NODE | self->next++;
    self->nodes[self->nodes_count++] = (Spn_Node){id, a, b, c};
    return id;
}


Fma_Graph spn_graph(const Spn_Network *self) {
    return (Fma_Graph){
        .nodes = self->packed, .constants = self->constants,
        .initial = self->initial,
        .outputs = {self->output_codes[0], self->output_codes[1],
            self->output_codes[2]},
        .node_count = (uint8_t)self->nodes_count,
        .param_count = (uint8_t)self->param_count,
        .const_count = self->constant_count,
        .delay = self->delayed ? self->delay : NULL,
        .steps = self->delayed ? self->steps : 1
    };
}


Fma_Plan spn_plan(const Spn_Network *self) {
    Fma_Plan plan = self->plan;
    plan.order = (uint8_t *)self->order;
    plan.slot = (uint8_t *)self->slots;
    return plan;
}


#ifdef SPN_R2
bool spn_constant_value(const Spn_Network *self, Spn_Id id, float *value) {
    static const float builtin[] = {0, 1, -1};

    if ((id & SPN_KIND) != SPN_CONSTANT || id - SPN_CONSTANT >= SPN_CONST) {
        return false;
    }

    size_t i = id - SPN_CONSTANT;
    if (i < 3) {
        *value = builtin[i];
        return true;
    }

    if (!(self->extra_defined & (1u << (i-3)))) {
        return false;
    }

    *value = self->extra_constants[i-3];
    return isfinite(*value);
}


static bool constant_used(const Spn_Network *n, Spn_Id id) {
    for (size_t j = 0; j < NN_CLASSES; j++) {
        if (n->outputs[j] == id) {
            return true;
        }
    }

    for (size_t j = 0; j < n->nodes_count; j++) {
        Spn_Node v = n->nodes[j];
        if (v.a == id || v.b == id || v.c == id) {
            return true;
        }
    }

    return false;
}


bool spn_constant_intern(Spn_Network *self, float value, Spn_Id *id) {
    if (!isfinite(value)) {
        return false;
    }

    for (size_t i = 0; i < SPN_CONST; i++) {
        float old;
        Spn_Id reference = SPN_CONSTANT + (Spn_Id)i;
        if (spn_constant_value(self, reference, &old) && old == value) {
            *id = reference;
            return true;
        }
    }

    for (size_t i = 3; i < SPN_CONST; i++) {
        Spn_Id reference = SPN_CONSTANT + (Spn_Id)i;
        if (!constant_used(self, reference)) {
            self->extra_constants[i-3] = value;
            self->extra_defined |= (uint8_t)(1u << (i-3));
            *id = reference;
            return true;
        }
    }

    return false;
}
#endif


/** @brief Translate a stable reference only during plan construction. */
static bool encode(Spn_Network *self, Spn_Id id, uint8_t *code) {
#ifndef SPN_R2
    static const float constants[] = {0, 1, -1};
#endif
    size_t index;

    switch (id & SPN_KIND) {
        case SPN_PARAM:
            index = spn_parameter_index(self, id);
            if (index == SIZE_MAX) {
                return false;
            }
            *code = (uint8_t)(FMA_P + index);
            return true;
        case SPN_NODE:
            index = spn_node_index(self, id);
            if (index == SIZE_MAX) {
                return false;
            }
            *code = (uint8_t)(FMA_N + index);
            return true;
        case SPN_CONSTANT: {
#ifdef SPN_R2
            float constant;
            if (!spn_constant_value(self, id, &constant)) {
                return false;
            }
#else
            index = id - SPN_CONSTANT;
            if (index >= SPN_CONST) {
                return false;
            }
            float constant = constants[index];
#endif
            for (size_t i = 0; i < self->constant_count; i++) {
                if (self->constants[i] == constant) {
                    *code = (uint8_t)(FMA_C + i);
                    return true;
                }
            }
            *code = FMA_C + self->constant_count;
            self->constants[self->constant_count++] = constant;
            return true;
        }
        default:
            if (id >= NN_INPUT_COUNT) {
                return false;
            }
            *code = (uint8_t)id;
            return true;
    }
}


bool spn_prepare(Spn_Network *self, size_t limit) {
    if (self->nodes_count > SPN_NODES || self->param_count > SPN_PARAMS
            || self->param_count > limit || self->outputs[2] != SPN_ZERO
            || self->next == 0 || self->next >= SPN_DELAY) {
        return false;
    }

    self->constant_count = 0;
    self->delayed = 0;
    if (!self->steps) self->steps = 1;
    if (self->steps > 8) return false;

    for (size_t i = 0; i < self->param_count; i++) {
        if ((self->ids[i] & SPN_KIND) != SPN_PARAM
                || spn_parameter_index(self, self->ids[i]) != i
                || (self->ids[i] & ~SPN_KIND) >= self->next
                || !isfinite(self->p[i]) || !isfinite(self->initial[i][0])
                || !isfinite(self->initial[i][1]) || self->initial[i][1] < 0) {
            return false;
        }
    }

    for (size_t i = 0; i < self->nodes_count; i++) {
        Spn_Node n = self->nodes[i];
        Fma_Node *packed = &self->packed[i];

        Spn_Id refs[] = {n.a,n.b,n.c};
        uint8_t mask = 0;
        for (size_t j=0;j<3;j++) {
            if (refs[j] & SPN_DELAY) {
                if ((refs[j] & SPN_KIND) != SPN_NODE) return false;
                mask |= 1u << j;
                self->delayed++;
            }
        }
        self->delay[i] = mask;
        if (self->delayed > 4) return false;
        if ((n.id & SPN_KIND) != SPN_NODE || spn_node_index(self, n.id) != i
                || (n.id & ~SPN_KIND) >= self->next
                || !encode(self, n.a & ~SPN_DELAY, &packed->a)
                || !encode(self, n.b & ~SPN_DELAY, &packed->b)
                || !encode(self, n.c & ~SPN_DELAY, &packed->c)) {
            return false;
        }
    }

    for (size_t i = 0; i < NN_CLASSES; i++) {
        if ((self->outputs[i]&SPN_DELAY) || !encode(self, self->outputs[i], &self->output_codes[i])) {
            return false;
        }
    }

    bool used[SPN_PARAMS] = {0};
    for (size_t i = 0; i < self->nodes_count; i++) {
        Fma_Node node = self->packed[i];
        uint8_t operands[] = {node.a, node.b, node.c};
        for (size_t k = 0; k < 3; k++) {
            if (operands[k] >= FMA_P && operands[k] < FMA_C) {
                used[operands[k] - FMA_P] = true;
            }
        }
    }
    for (size_t i = 0; i < NN_CLASSES; i++) {
        uint8_t code = self->output_codes[i];
        if (code >= FMA_P && code < FMA_C) {
            used[code - FMA_P] = true;
        }
    }
    for (size_t i = 0; i < self->param_count; i++) {
        if (!used[i]) {
            return false;
        }
    }
    Fma_Graph graph = spn_graph(self);
    Fma_Plan plan = {.order = self->order, .slot = self->slots};

    if (!fma_prepare(&graph, &plan) || plan.depth > SPN_DEPTH) {
        return false;
    }

    self->plan = plan;
    self->plan.order = NULL;
    self->plan.slot = NULL;
    return true;
}


void spn_logits(const Spn_Network *self, const float *x, float *logits) {
    Fma_Graph graph = spn_graph(self);
    Fma_Plan plan = spn_plan(self);
    fma_logits(&graph, &plan, x, self->p, logits);
}


size_t spn_work(const Spn_Network *self) {
    return self->nodes_count * (self->delayed ? self->steps : 1);
}

size_t spn_memory(const Spn_Network *self) {
    return sizeof(Fma_Graph) - sizeof(void *)*2 + sizeof(Fma_Plan)
            + (self->delayed ? self->nodes_count * (1 + sizeof(float)) : 0)
            + self->nodes_count * (sizeof(Fma_Node) + 2)
            + sizeof(float) * (self->param_count + self->constant_count
                    + self->plan.slots + NN_CLASSES);
}
