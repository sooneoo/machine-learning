#!/usr/bin/env python3
"""Write a reproducible manifest and equivalent straight-line C for the grid."""
import itertools as it
import json
import math
from pathlib import Path
import sys

P, C, N = 4, 36, 44


class Graph:
    def __init__(self):
        self.nodes, self.constants, self.initial = [], [], []

    def node(self, a, b, c):
        self.nodes.append((a, b, c))
        return N + len(self.nodes) - 1

    def constant(self, value):
        if value not in self.constants:
            self.constants.append(value)
        return C + self.constants.index(value)

    def parameter(self, center=0.0, span=0.0):
        self.initial.append((center, span))
        return P + len(self.initial) - 1

    def affine(self, signals, span, bias=None):
        output = self.parameter() if bias is None else bias
        for signal in signals:
            output = self.node(signal, self.parameter(span=span), output)
        return output

    def heads(self, features, count):
        span = math.sqrt(6 / (len(features) + count))
        out = [self.affine(features, span) for _ in range(count)]
        return out + [self.constant(0.0)] * (3 - count)

    def value(self, operand):
        if operand < P:
            return f"x[{operand}]"
        if operand < C:
            return f"p[{operand-P}]"
        if operand < N:
            return literal(self.constants[operand-C])
        return f"v{operand-N}"

    def ablate(self, outputs):
        candidate = Graph()
        candidate.initial = self.initial.copy()
        convert = {x: x for x in range(C)}
        convert.update((C + i, candidate.constant(c))
                       for i, c in enumerate(self.constants))
        depends = set(range(P))
        changed = False
        for old, (a, b, c) in enumerate(self.nodes, N):
            if a in depends and b in depends:
                # Preserve both input paths while replacing their product by a sum.
                total = candidate.node(convert[a], candidate.constant(1.0), convert[b])
                if c >= C and c < N and self.constants[c-C] == 0:
                    convert[old] = total
                else:
                    convert[old] = candidate.node(total, candidate.constant(1.0), convert[c])
                changed = True
            else:
                convert[old] = candidate.node(convert[a], convert[b], convert[c])
            if a in depends or b in depends or c in depends:
                depends.add(old)
        return (candidate, [convert[o] for o in outputs]) if changed else None


def literal(value):
    return float(value).hex() + "f"


def ordinal(xs, form):
    g = Graph()
    one = g.constant(1.0)
    mean = xs[0]
    for x in xs[1:]:
        mean = g.node(x, one, mean)
    if len(xs) > 1:
        mean = g.node(mean, g.constant(1 / len(xs)), g.constant(0))
    if form == 3:
        # (1 + v*s)*s keeps an active direct path at initialization.
        scale = g.node(mean, g.parameter(), one)
        mean = g.node(mean, scale, g.constant(0))
    left = g.parameter(-0.25)
    right = left if form == 1 else g.parameter(-0.25)
    return g, [g.node(mean, g.constant(-1), left), g.constant(0),
               g.node(mean, one, right)]


def fixed_forms(xs):
    sq = [(x, x) for x in xs]
    pair = list(it.combinations(xs, 2))
    yield "squares", [], sq, True
    yield "raw-squares", xs, sq, True
    if pair:
        yield "products", [], pair, False
        yield "raw-products", xs, pair, False
        yield "raw-all", xs, sq + pair, True
        for a, b in sq + pair:
            yield f"raw-{a}{b}", xs, [(a, b)], False


def projected(xs, form, heads):
    g = Graph()
    span = 0.5 * math.sqrt(6 / (len(xs) + 1))
    first_bias = g.parameter() if form == "shared" else None
    z = g.affine(xs, span, first_bias)
    if form in ("single", "skip"):
        h = g.node(z, z, z)
        signals = [h] if form == "single" else [z, h]
    else:
        z2 = g.affine(xs, span, first_bias)
        product = g.node(z, z2, g.constant(0.0))
        if form == "deep":
            signals = [g.node(product, product, product)]
        elif form == "product":
            signals = [product]
        else:
            signals = [z, z2, product]
    return g, g.heads(signals, heads)


def grid():
    for mask in range(1, 16):
        xs = [x for x in range(4) if mask & (1 << x)]
        for form in (1, 2, 3):
            g, out = ordinal(xs, form)
            yield f"ordinal-{form}-{mask}", "learned" if form == 3 else "affine", mask, 2, g, out
        for heads in (2, 3):
            g = Graph()
            out = g.heads(xs, heads)
            yield f"affine-{heads}-{mask}", "affine", mask, heads, g, out
        for form, raw, quadratic, allow_three in fixed_forms(xs):
            for heads in (2, 3):
                if heads == 3 and (not allow_three or 3*(len(raw)+len(quadratic)+1) > 32):
                    continue
                g = Graph()
                zero = g.constant(0.0)
                features = raw + [g.node(a, b, zero) for a, b in quadratic]
                out = g.heads(features, heads)
                yield f"fixed-{form}-{heads}-{mask}", "fixed", mask, heads, g, out
        for form in ("single", "skip", "product", "pair-skip", "shared", "deep"):
            for heads in ((2, 3) if form in ("single", "pair-skip") else (2,)):
                g, out = projected(xs, form, heads)
                yield f"learned-{form}-{heads}-{mask}", "learned", mask, heads, g, out


def emit(c_path, manifest_path):
    primary = list(grid())
    assert len(primary) == 350
    ablations = []
    for name, family, mask, heads, graph, out in primary:
        result = graph.ablate(out)
        if result is not None:
            ablations.append((f"ablation-{name}", "ablation", mask, heads, *result, name))

    functions, descriptors, manifest = [], [], []
    for index, (name, family, mask, heads, g, out, *base) in enumerate(
            [(*row, "") for row in primary] + ablations):
        assert len(g.nodes) <= 96 and len(g.initial) <= 32 and len(g.constants) <= 8
        function = [f"static void f{index}(const float *x, const float *p, float *out) {{",
                    "    (void)x;", "    (void)p;"]
        for j, (a, b, c) in enumerate(g.nodes):
            va, vb, vc = map(g.value, (a, b, c))
            function.append(f"    float v{j} = fmaf({va}, {vb}, {vc});")
        function.extend(f"    out[{j}] = {g.value(ref)};" for j, ref in enumerate(out))
        function.append("}")
        functions.append("\n".join(function))
        nodes = ", ".join("{%d, %d, %d}" % row for row in g.nodes)
        constants = ", ".join(map(literal, g.constants))
        initial = ", ".join("{" + ", ".join(map(literal, row)) + "}"
                            for row in g.initial)
        descriptors.append(
            f'    {{"{name}", "{family}", "{base[0]}", {mask}, {heads}, '
            f'{{(const Fma_Node[]){{{nodes}}}, ' +
            (f'(const float[]){{{constants}}}, ' if constants else 'NULL, ')
            + f'(const float[][2]){{{initial}}}, '
            f'{{{", ".join(map(str, out))}}}, {len(g.nodes)}, {len(g.constants)}, '
            f'{len(g.initial)}}}, f{index}}}')
        manifest.append(dict(index=index, name=name, family=family, base=base[0],
                             mask=mask, heads=heads, nodes=g.nodes,
                             constants=g.constants, initial=g.initial, outputs=out))
    c_path.write_text('#include <math.h>\n#include "fma/fma_network.h"\n\n'
                      + "\n\n".join(functions)
                      + "\n\nconst Fma_Candidate fma_candidates[] = {\n"
                      + ",\n".join(descriptors) + "\n};\n"
                      "const size_t fma_candidate_count = sizeof(fma_candidates)\n"
                      "        / sizeof(fma_candidates[0]);\n")
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    emit(Path(sys.argv[1]), Path(sys.argv[2]))
