/** @file spn_structure.c */
#include <math.h>
#include "spn/spn_structure.h"
#include "nn/detail/random.h"


static size_t draw(uint64_t *rng, size_t count) {
    return (size_t)(nn_random_next(rng) % count);
}


const char *spn_mutation_name(Spn_Mutation kind) {
    static const char *names[] = {"input", "node", "rewire", "remove_node",
        "remove_parameter", "share_node", "share_parameter", "split", "clean", "delay", "drop_delay"};
    return names[kind];
}


static Spn_Id signal(const Spn_Network *n, uint64_t *rng) {
    size_t i = draw(rng, NN_INPUT_COUNT + n->nodes_count);
    return i < NN_INPUT_COUNT ? (Spn_Id)i : n->nodes[i-NN_INPUT_COUNT].id;
}


static Spn_Id operand(const Spn_Network *n, uint64_t *rng) {
    size_t i = draw(rng, NN_INPUT_COUNT + n->nodes_count + n->param_count + 3);

    if (i < NN_INPUT_COUNT) {
        return (Spn_Id)i;
    }
    i -= NN_INPUT_COUNT;
    if (i < n->nodes_count) {
        return n->nodes[i].id;
    }
    i -= n->nodes_count;
    if (i < n->param_count) {
        return n->ids[i];
    }
    return SPN_CONSTANT + (Spn_Id)(i-n->param_count);
}


static Spn_Id *location(Spn_Network *n, size_t index) {
    if (index < 2) {
        return &n->outputs[index];
    }
    index -= 2;
    Spn_Node *node = &n->nodes[index / 3];
    switch (index % 3) {
        case 0: return &node->a;
        case 1: return &node->b;
        default: return &node->c;
    }
}


static void replace(Spn_Network *n, Spn_Id from, Spn_Id to) {
    for (size_t i = 0; i < 2 + 3 * n->nodes_count; i++) {
        Spn_Id *value = location(n, i);

        if ((*value & ~SPN_DELAY) == from) {
            *value = to | (((to & SPN_KIND)==SPN_NODE) ? (*value & SPN_DELAY) : 0);
        }
    }
}


static Spn_Id parameter(Spn_Optimizer *s, float value, float center,
        float span) {
    size_t i = s->network.param_count;
    Spn_Id id = spn_parameter(&s->network, value, center, span);
    if (id) {
        s->adam[i] = (Spn_Adam){.beta1 = 1, .beta2 = 1};
    }
    return id;
}


bool spn_mutate(Spn_Optimizer *self, Spn_Mutation kind, uint64_t *rng,
        size_t limit, bool guided, Spn_Edit *edit) {
    Spn_Optimizer copy = *self;
    Spn_Network *n = &copy.network;
    *edit = (Spn_Edit){.kind = kind};

    switch (kind) {
        case SPN_ADD_DELAY: {
            size_t target = draw(rng,2);
            Spn_Id old=n->outputs[target];
            Spn_Id p=parameter(&copy,0,0,0.1f);
            if (!p) return false;
            Spn_Id source=n->nodes_count && draw(rng,2) ?
                    n->nodes[draw(rng,n->nodes_count)].id : SPN_NODE | n->next;
            Spn_Id added=spn_node(n,p,source|SPN_DELAY,old);
            if (!added) return false;
            n->outputs[target]=added;
            edit->source=source;
            edit->target=old;
            edit->replacement=added;
            edit->neutral=true;
            break;
        }
        case SPN_DROP_DELAY: {
            if (!n->delayed) return false;
            size_t target=draw(rng,n->delayed);
            for (size_t j=2;j<2+3*n->nodes_count;j++) {
                Spn_Id *slot=location(n,j);
                if ((*slot & SPN_DELAY) && target--==0) {
                    edit->target=*slot;
                    *slot=draw(rng,2) ? SPN_ZERO : (*slot & ~SPN_DELAY);
                    edit->replacement=*slot;
                    break;
                }
            }
            break;
        }
        case SPN_ADD_INPUT:
        case SPN_ADD_NODE: {
            size_t target = draw(rng, 2);
            Spn_Id old = n->outputs[target];
            Spn_Id h = signal(n, rng);
            if (kind == SPN_ADD_INPUT && guided && n->plan.features != 15) {
                for (size_t step = 0; step < NN_INPUT_COUNT; step++) {
                    size_t x = ((size_t)h + step) % NN_INPUT_COUNT;
                    if (!(n->plan.features & (1u << x))) {
                        h = (Spn_Id)x;
                        break;
                    }
                }
            }
            if (kind == SPN_ADD_NODE) {
                Spn_Id b = signal(n, rng);
                Spn_Id c = draw(rng, 2) ? h : SPN_ZERO;
                h = spn_node(n, h, b, c);
                if (!h) {
                    return false;
                }
            }
            Spn_Id p = parameter(&copy, 0, 0, 0.1f);
            if (!p) {
                return false;
            }
            Spn_Id added = spn_node(n, p, h, old);
            if (!added) {
                return false;
            }
            n->outputs[target] = added;
            edit->source = h;
            edit->target = old;
            edit->replacement = added;
            edit->neutral = true;
            break;
        }
        case SPN_REWIRE: {
            Spn_Id *slot = location(n, draw(rng, 2 + n->nodes_count * 3));
            edit->target = *slot;
            edit->replacement = operand(n, rng);
            *slot = edit->replacement;
            if (edit->target == edit->replacement) {
                return false;
            }
            break;
        }
        case SPN_REMOVE_NODE:
        case SPN_SHARE_NODE:
        case SPN_CLEAN: {
            if (!n->nodes_count) {
                return false;
            }
            size_t i = draw(rng, n->nodes_count);
            Spn_Node node = n->nodes[i];
            Spn_Id replacement = node.c;
            if (kind == SPN_SHARE_NODE) {
                if (n->nodes_count < 2) {
                    return false;
                }
                size_t j = (i + 1 + draw(rng, n->nodes_count - 1))
                        % n->nodes_count;
                Spn_Node other = n->nodes[j];
                replacement = other.id;
                edit->neutral = !n->delayed && node.a == other.a && node.b == other.b
                        && node.c == other.c;
            } else if (kind == SPN_CLEAN) {
                if (n->delayed) return false;
                if (node.a == SPN_ONE && node.c == SPN_ZERO) {
                    replacement = node.b;
                } else if (node.b == SPN_ONE && node.c == SPN_ZERO) {
                    replacement = node.a;
                } else if (node.a != SPN_ZERO && node.b != SPN_ZERO) {
                    return false;
                }
                edit->neutral = true;
            }
            edit->target = node.id;
            edit->replacement = replacement;
            replace(n, node.id, replacement);
            break;
        }
        case SPN_REMOVE_PARAMETER: {
            if (!n->param_count) {
                return false;
            }
            size_t i = draw(rng, n->param_count);
            if (guided && draw(rng, 2)) {
                for (size_t j = 0; j < n->param_count; j++) {
                    if (fabsf(n->p[j]) < fabsf(n->p[i])) {
                        i = j;
                    }
                }
            }
            edit->target = n->ids[i];
            edit->replacement = SPN_ZERO;
            replace(n, edit->target, edit->replacement);
            break;
        }
        case SPN_SHARE_PARAMETER: {
            if (n->param_count < 2) {
                return false;
            }
            size_t i = draw(rng, n->param_count);
            size_t j = (i + 1 + draw(rng, n->param_count - 1))
                    % n->param_count;
            if (guided && draw(rng, 2)) {
                for (size_t k = 0; k < n->param_count; k++) {
                    if (k != i && fabsf(n->p[k] - n->p[i])
                            < fabsf(n->p[j] - n->p[i])) {
                        j = k;
                    }
                }
            }
            edit->target = n->ids[i];
            edit->replacement = n->ids[j];
            n->p[j] = 0.5f * n->p[i] + 0.5f * n->p[j];
            copy.adam[j] = (Spn_Adam){.beta1 = 1, .beta2 = 1};
            replace(n, edit->target, edit->replacement);
            break;
        }
        case SPN_SPLIT_PARAMETER: {
            size_t slots = 2 + n->nodes_count * 3;
            Spn_Id *slot = location(n, draw(rng, slots));
            size_t i = spn_parameter_index(n, *slot);
            if (i == SIZE_MAX) {
                return false;
            }
            size_t uses = 0;
            for (size_t j = 0; j < slots; j++) {
                uses += *location(n, j) == *slot;
            }
            if (uses < 2) {
                return false;
            }
            Spn_Id p = parameter(&copy, n->p[i], n->initial[i][0],
                    n->initial[i][1]);
            if (!p) {
                return false;
            }
            edit->target = *slot;
            edit->replacement = p;
            edit->neutral = true;
            *slot = p;
            break;
        }
        default:
            return false;
    }

    if (n->param_count > limit || !spn_compact(&copy, limit)) {
        return false;
    }

    *self = copy;
    return true;
}
