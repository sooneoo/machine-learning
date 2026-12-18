/** @file fma_optimizer.c */
#include "fma/detail.h"
#include "fma/fma_optimizer.h"
#include "nn/detail/random.h"


void fma_initialize(const Fma_Graph *graph, float *p, uint64_t seed) {
    for (size_t i = 0; i < graph->param_count; i++) {
        float draw = (float)(nn_random_next(&seed) >> 40) * 0x1p-24f;
        p[i] = graph->initial[i][0] + (2.0f * draw - 1.0f)
                * graph->initial[i][1];
    }
}


/** @brief Ignore constant adjoints and input adjoints when unrequested. */
static void add(uint8_t id, float value, float *nodes, float *parameters,
        float *inputs) {
    if (id >= FMA_N) {
        nodes[id - FMA_N] += value;
    } else if (id >= FMA_P && id < FMA_C && parameters != NULL) {
        parameters[id - FMA_P] += value;
    } else if (id < FMA_P && inputs != NULL) {
        inputs[id] += value;
    }
}


static void temporal_backward(const Fma_Graph *g,const Fma_Plan *plan,
        const float *x,const float *p,const float *values,const float *dlogit,
        float *gradient,float *inputs) {
    float adj[8][FMA_NODES] = {{0}};
    for (unsigned j=0;j<NN_CLASSES;j++)
        add(g->outputs[j],dlogit[j],adj[g->steps-1],gradient,inputs);
    for (unsigned t=g->steps;t-->0;) {
        const float *current=values+t*g->node_count;
        for (unsigned j=g->node_count;j-->0;) {
            unsigned i=plan->order[j];
            Fma_Node n=g->nodes[i];
            uint8_t refs[]={n.a,n.b,n.c};
            float v[3];
            for (unsigned k=0;k<3;k++)
                v[k]=(g->delay[i]&(1u<<k)) ?
                    (t ? (values+(t-1)*g->node_count)[refs[k]-FMA_N]:0) :
                    fma_read(g,x,p,current,NULL,refs[k]);
            float w=adj[t][i], dv[]={w*v[1],w*v[0],w};
            for (unsigned k=0;k<3;k++) {
                if (g->delay[i]&(1u<<k)) {
                    if (t) adj[t-1][refs[k]-FMA_N]+=dv[k];
                } else add(refs[k],dv[k],adj[t],gradient,inputs);
            }
        }
    }
}


void fma_backward(const Fma_Graph *graph, const Fma_Plan *plan, const float *x,
        const float *p, const float *values, const float *dlogit,
        float *gradient, float *input_gradient) {
    if (graph->delay) {
        temporal_backward(graph,plan,x,p,values,dlogit,gradient,input_gradient);
        return;
    }
    float adjoint[graph->node_count > 0 ? graph->node_count : 1];

    for (size_t i = 0; i < graph->node_count; i++) {
        adjoint[i] = 0;
    }

    for (size_t j = 0; j < NN_CLASSES; j++) {
        add(graph->outputs[j], dlogit[j], adjoint, gradient, input_gradient);
    }

    for (size_t t = graph->node_count; t-- > 0;) {
        uint8_t i = plan->order[t];
        Fma_Node n = graph->nodes[i];
        float a = fma_read(graph, x, p, values, NULL, n.a);
        float b = fma_read(graph, x, p, values, NULL, n.b);
        float g = adjoint[i];
        add(n.a, g * b, adjoint, gradient, input_gradient);
        add(n.b, g * a, adjoint, gradient, input_gradient);
        add(n.c, g, adjoint, gradient, input_gradient);
    }
}
