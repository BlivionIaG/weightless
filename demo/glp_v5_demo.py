#!/usr/bin/env python3
"""Show the practical difference between v4 project and v5 set/basis/gate.

This is a toy hidden-state demo, not a model-quality benchmark. It applies the
formulas in docs/spec/GLP.md to three-dimensional states:

    [French, Formal, Capability]

Run:

    python3 demo/glp_v5_demo.py
"""

from __future__ import annotations

from typing import Sequence

Vector = list[float]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def add(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x + y for x, y in zip(a, b)]


def scale(a: Sequence[float], factor: float) -> Vector:
    return [x * factor for x in a]


def show(v: Sequence[float]) -> str:
    return "[" + ", ".join(f"{x:5.2f}" for x in v) + "]"


def project_v4(h: Sequence[float], u: Sequence[float], alpha: float) -> Vector:
    """v4 project: h - alpha * (h . u) * u."""
    return add(h, scale(u, -alpha * dot(h, u)))


def set_v5(
    h: Sequence[float],
    u: Sequence[float],
    positive: float,
    negative: float,
    alpha: float,
    gate: float = 1.0,
) -> Vector:
    """v5 set: move h.u to the anchor-derived target; g scales displacement."""
    target = 0.5 * (1.0 + alpha) * positive + 0.5 * (1.0 - alpha) * negative
    g = max(0.0, min(1.0, gate))
    return add(h, scale(u, g * (target - dot(h, u))))


def project_rank_v4(
    h: Sequence[float], directions: Sequence[Sequence[float]], alphas: Sequence[float]
) -> Vector:
    out = list(h)
    for u, alpha in zip(directions, alphas):
        out = project_v4(out, u, alpha)
    return out


def set_basis_v5(
    h: Sequence[float],
    directions: Sequence[Sequence[float]],
    positive: Sequence[float],
    negative: Sequence[float],
    alpha: Sequence[float],
    mix: Sequence[float],
) -> Vector:
    """v5 basis with orthonormal Q and V=I (the demo's simple case)."""
    coords = [dot(h, q) for q in directions]
    targets = [
        0.5 * (1.0 + a) * pos + 0.5 * (1.0 - a) * neg
        for a, pos, neg in zip(alpha, positive, negative)
    ]
    wanted = [
        (1.0 - m) * c + m * t for c, m, t in zip(coords, mix, targets)
    ]
    out = list(h)
    for q, current, target in zip(directions, coords, wanted):
        out = add(out, scale(q, target - current))
    return out


def main() -> None:
    # French = axis 0, Formal = axis 1, Capability = axis 2.
    french = [1.0, 0.0, 0.0]
    formal = [0.0, 1.0, 0.0]

    print("Toy state: [French, Formal, Capability]")
    print()

    print("1. One fixed file, two starting points, applied twice")
    print("   v4: fixed alpha=0.5; v5: set target=1 (anchors 2 -> 0, alpha=0)")
    for name, h in (("A", [2.0, 1.0, 5.0]), ("B", [0.5, 1.0, 5.0])):
        v4_once = project_v4(h, french, 0.5)
        v4_twice = project_v4(v4_once, french, 0.5)
        v5_once = set_v5(h, french, 2.0, 0.0, 0.0)
        v5_twice = set_v5(v5_once, french, 2.0, 0.0, 0.0)
        print(f"   token {name}: start {show(h)}")
        print(f"     v4  {show(v4_once)} -> {show(v4_twice)}")
        print(f"     v5  {show(v5_once)} -> {show(v5_twice)}")
    print("   v4 drifts on the second pass; v5 holds the target.")
    print("   (v5 alpha=0 is the midpoint between anchors; it is not the off switch.)")
    print()

    print("2. One file, two tokens, conditional application")
    print("   v4: project alpha=1 on every token")
    print("   v5: set target=0, gate=1 on target and gate=0 on benign")
    for name, h, gate in (
        ("target", [2.0, 1.0, 5.0], 1.0),
        ("benign", [0.1, 1.0, 5.0], 0.0),
    ):
        v4 = project_v4(h, french, 1.0)
        v5 = set_v5(h, french, 1.0, -1.0, 0.0, gate)
        print(f"   token {name:6s}: start {show(h)}")
        print(f"     v4  {show(v4)}")
        print(f"     v5  {show(v5)}")
    print("   v4 edits the benign token too; v5 leaves it untouched.")
    print()

    print("3. One file, two attributes, composition")
    print("   v4: project French and Formal with fixed alpha=1")
    print("   v5: basis target French=3, Formal=-1, mix=1,1")
    h = [1.0, 2.0, 5.0]
    v4_rank2 = project_rank_v4(h, [french, formal], [1.0, 1.0])
    v5_mix_both = set_basis_v5(
        h,
        [french, formal],
        positive=[4.0, 0.0],
        negative=[0.0, -4.0],
        alpha=[0.5, 0.5],
        mix=[1.0, 1.0],
    )
    v5_hold_formal = set_basis_v5(
        h,
        [french, formal],
        positive=[4.0, 0.0],
        negative=[0.0, -4.0],
        alpha=[0.5, 0.5],
        mix=[1.0, 0.0],
    )
    print(f"   start            {show(h)}")
    print(f"   v4 rank-2        {show(v4_rank2)}")
    print(f"   v5 basis both    {show(v5_mix_both)}")
    print(f"   v5 basis hold    {show(v5_hold_formal)}")
    print("   v4 removes both; v5 sets targets and can hold Formal with mix=0.")
    print()

    print("What this shows:")
    print("  - v4 has one static removal fraction; v5 carries a target.")
    print("  - v4 repeated application is not idempotent; v5 set is.")
    print("  - v5 gate can apply only where the file says it should.")
    print("  - v5 basis carries per-attribute targets and can hold another axis.")
    print("This is a semantics demo, not evidence of model quality.")


if __name__ == "__main__":
    main()
