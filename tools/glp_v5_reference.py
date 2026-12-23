"""Float64 reference for the GLP v5 proposal.

This module is not a GGUF reader. It implements the equations in
``docs/spec/GLP-v5.md`` so the normative text, the conformance checks, and the
property tests use one definition.

Only the Python standard library is used.
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Vec = List[float]
Mat = List[List[float]]


class GlpV5Error(ValueError):
    """A v5 file or argument violates the proposal."""


# ---------------------------------------------------------------------------
# vector helpers
# ---------------------------------------------------------------------------

def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def unit(a: Sequence[float]) -> Vec:
    n = norm(a)
    if n == 0.0:
        raise GlpV5Error("zero vector")
    return [x / n for x in a]


def sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return [x - y for x, y in zip(a, b)]


def add(a: Sequence[float], b: Sequence[float]) -> Vec:
    return [x + y for x, y in zip(a, b)]


def scaled(a: Sequence[float], s: float) -> Vec:
    return [x * s for x in a]


def axpy(s: float, x: Sequence[float], y: Sequence[float]) -> Vec:
    return [xi + s * yi for xi, yi in zip(x, y)]


# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------

def centered_direction(u: Sequence[float], center: Sequence[float]) -> Vec:
    """u_c = unit(u - (u.c / c.c) c).  GLP v5 section 2.2."""
    cc = dot(center, center)
    if cc <= 0.0:
        raise GlpV5Error("center must be nonzero")
    return unit(sub(u, scaled(center, dot(u, center) / cc)))


def project(h: Sequence[float], u: Sequence[float], alpha: float = 1.0) -> Vec:
    """v4 orthogonal projection."""
    return axpy(-alpha * dot(h, u), h, u)


def project_centered(h: Sequence[float], u: Sequence[float],
                     center: Sequence[float], alpha: float = 1.0) -> Vec:
    """v5 centered ablation."""
    return project(h, centered_direction(u, center), alpha)


def set_coordinate(h: Sequence[float], u: Sequence[float], a: float, b: float,
                   alpha: float) -> Vec:
    """v5 parameterized steering, rank 1.  GLP v5 section 3.2."""
    if not -1.0 <= alpha <= 1.0:
        raise GlpV5Error("set alpha outside [-1, 1]")
    t = ((1.0 + alpha) / 2.0) * a + ((1.0 - alpha) / 2.0) * b
    return axpy(t - dot(h, u), h, u)


def set_rank(h: Sequence[float], us: Sequence[Sequence[float]],
             a: Sequence[float], b: Sequence[float],
             alphas: Sequence[float]) -> Vec:
    """v5 set on an orthonormal rank-k basis."""
    if not (len(us) == len(a) == len(b) == len(alphas)):
        raise GlpV5Error("rank mismatch")
    out = list(h)
    for u, aj, bj, alpha in zip(us, a, b, alphas):
        out = set_coordinate(out, u, aj, bj, alpha)
    return out


def is_orthonormal(us: Sequence[Sequence[float]], tol: float = 1e-3) -> bool:
    k = len(us)
    for i in range(k):
        for j in range(k):
            target = 1.0 if i == j else 0.0
            if abs(dot(us[i], us[j]) - target) > tol:
                return False
    return True


def solve(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> Vec:
    """Gaussian elimination with partial pivoting; small k only."""
    n = len(matrix)
    if len(rhs) != n or any(len(row) != n for row in matrix):
        raise GlpV5Error("matrix shape mismatch")
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise GlpV5Error("singular matrix")
        a[col], a[pivot] = a[pivot], a[col]
        pv = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / pv
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                a[r][c] -= factor * a[col][c]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        out[r] = (a[r][n] - math.fsum(a[r][c] * out[c]
                                      for c in range(r + 1, n))) / a[r][r]
    return out


def basis_apply(x: Sequence[float], Q: Sequence[Sequence[float]],
                V: Sequence[Sequence[float]], a: Sequence[float],
                b: Sequence[float], alphas: Sequence[float],
                center: Optional[Sequence[float]] = None) -> Vec:
    """v5 basis composition.  GLP v5 section 4.2."""
    k = len(Q)
    if len(V) != k or any(len(row) != k for row in V):
        raise GlpV5Error("V must be k x k")
    if not (len(a) == len(b) == len(alphas) == k):
        raise GlpV5Error("basis target/alpha length mismatch")
    if not is_orthonormal(Q):
        raise GlpV5Error("basis Q is not orthonormal")
    c = list(center) if center is not None else [0.0] * len(x)
    xc = sub(x, c)
    q = [dot(xc, qj) for qj in Q]
    # V must be invertible. solve(V, q) is the coordinate map; discard the
    # result, the transform below uses V z' directly.
    solve(V, q)
    r = list(xc)
    for qj, col in zip(q, Q):
        r = axpy(-qj, r, col)
    if any(not -1.0 <= al <= 1.0 for al in alphas):
        raise GlpV5Error("basis alpha outside [-1, 1]")
    zp = [((1.0 + al) / 2.0) * aj + ((1.0 - al) / 2.0) * bj
          for aj, bj, al in zip(a, b, alphas)]
    y = [dot(row, zp) for row in V]
    out = list(r)
    for yj, col in zip(y, Q):
        out = axpy(yj, out, col)
    return add(out, c)


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------

def gate_linear(h: Sequence[float], w: Sequence[float], b: float,
                activation: str = "identity") -> float:
    g = dot(h, w) + b
    if activation == "identity":
        return g
    if activation == "sigmoid":
        return 1.0 / (1.0 + math.exp(-g))
    if activation == "relu":
        return max(0.0, g)
    raise GlpV5Error("unknown gate activation: %s" % activation)


def _logpdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0.0:
        raise GlpV5Error("sigma must be positive")
    z = (x - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def gate_posterior(h: Sequence[float], mask: Sequence[float],
                   mu_pos: Sequence[float], mu_neg: Sequence[float],
                   sigma_pos: Sequence[float], sigma_neg: Sequence[float],
                   hard: bool = False) -> Vec:
    out = []
    for hd, m, mp, mn, sp, sn in zip(h, mask, mu_pos, mu_neg,
                                     sigma_pos, sigma_neg):
        if m == 0.0:
            out.append(0.0)
            continue
        lr = _logpdf(hd, mp, sp) - _logpdf(hd, mn, sn)
        if hard:
            out.append(1.0 if lr > 0.0 else 0.0)
        else:
            out.append(1.0 / (1.0 + math.exp(-lr)))
    return out


def gated_add(h: Sequence[float], u: Sequence[float], alpha: float,
              g: Sequence[float]) -> Vec:
    """v5 posterior gate on add: h_d += alpha * g_d * u_d."""
    return [hd + alpha * gd * ud for hd, gd, ud in zip(h, g, u)]


# ---------------------------------------------------------------------------
# logits site
# ---------------------------------------------------------------------------

def logits_footprint(u: Sequence[float], gain: Sequence[float],
                     W_U: Sequence[Sequence[float]]) -> Vec:
    gu = [g * ui for g, ui in zip(gain, u)]
    return [dot(row, gu) for row in W_U]


def apply_logits(logits: Sequence[float], h: Sequence[float],
                 u: Sequence[float], gain: Sequence[float],
                 W_U: Sequence[Sequence[float]], alpha: float = 1.0) -> Vec:
    """logits -= alpha * (h.u) * W_U (gain * u)."""
    s = alpha * dot(h, u)
    return [lg - s * fp for lg, fp in
            zip(logits, logits_footprint(u, gain, W_U))]


# ---------------------------------------------------------------------------
# hashing order
# ---------------------------------------------------------------------------

GROUPS = ("direction.", "probe.", "center.", "target.", "basis.", "gate.")


def _group(name: str) -> int:
    for i, prefix in enumerate(GROUPS):
        if name.startswith(prefix):
            return i
    raise GlpV5Error("tensor is not part of a v5 hash group: %s" % name)


def _ints(name: str) -> List[int]:
    return [int(part) for part in name.split(".") if part.isdigit()]


def canonical_order(names: Iterable[str]) -> List[str]:
    """Numeric (layer, direction, name) order, grouped as in GLP v5 section 9."""
    def key(name: str):
        ints = _ints(name)
        layer = ints[0] if ints else 0
        direction = ints[1] if len(ints) > 1 else 0
        return (_group(name), layer, direction, name)

    return sorted(names, key=key)


def content_sha256(tensors: Dict[str, Sequence[float]]) -> str:
    """Canonical v5 hash over the present tensors."""
    digest = hashlib.sha256()
    for name in canonical_order(tensors):
        for value in tensors[name]:
            digest.update(struct.pack("<f", float(value)))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# conformance checks used by the tests
# ---------------------------------------------------------------------------

V5_KEYS = {
    "glp.gate", "glp.gate.scope", "glp.gate.phase", "glp.gate.activation",
    "glp.gate.hard", "glp.contrast_kind", "glp.capture_sha256",
    "glp.estimator", "glp.diagnostics", "glp.language_pair",
    "glp.validation_json",
}


def _direction_layers(tensors: Iterable[str]) -> List[Tuple[int, int]]:
    out = []
    for name in tensors:
        if name.startswith("direction."):
            ints = _ints(name)
            out.append((ints[0], ints[1] if len(ints) > 1 else 0))
    return sorted(set(out))


def _has(tensors: Iterable[str], prefix: str) -> bool:
    return any(name.startswith(prefix) for name in tensors)


def _scales_positive(meta: Dict[str, str]) -> bool:
    for item in meta.get("glp.dir_scales", "").split(","):
        item = item.strip()
        if item and float(item) <= 0.0:
            return False
    for item in meta.get("glp.layer_scales", "").split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item.split(":", 1)[1])
        if value <= 0.0:
            return False
    return True


def validate(meta: Dict[str, str], tensors: Iterable[str]) -> None:
    """Mechanical v5 checks.  Values and shapes are checked by the reader."""
    tensors = list(tensors)
    version = int(meta.get("glp.spec_version", 0))
    if version > 5:
        raise GlpV5Error("unsupported spec_version %d" % version)

    v5_meta = [key for key in meta if key in V5_KEYS]
    v5_tensors = [name for name in tensors
                  if name.startswith(("center.", "target.", "basis.", "gate."))]
    if version < 5 and (v5_meta or v5_tensors):
        raise GlpV5Error("v5 key or tensor in a pre-v5 file")
    if version < 5:
        return

    mode = meta.get("glp.mode", "project")
    if mode not in ("add", "project", "set", "basis"):
        raise GlpV5Error("unknown mode %s" % mode)
    if "glp.clamp_tau" in meta or "glp.layer_taus" in meta:
        raise GlpV5Error("clamp thresholds are reserved in v5")
    if meta.get("glp.hook_point") == "hc_fold_pre_engram":
        convention = meta.get("glp.stream_convention")
        if convention not in (None, "mean"):
            raise GlpV5Error("fold site admits only the mean convention")

    gate = meta.get("glp.gate", "none")
    if gate not in ("none", "linear", "posterior"):
        raise GlpV5Error("unknown or reserved gate %s" % gate)
    if gate == "none" and _has(tensors, "gate."):
        raise GlpV5Error("gate tensors without glp.gate")
    if gate == "posterior" and mode != "add":
        raise GlpV5Error("posterior gate is defined for add only")
    if gate != "none" and meta.get("glp.gate.phase", "both") not in (
            "both", "prefill", "decode"):
        raise GlpV5Error("unknown gate phase")
    if gate == "linear":
        if meta.get("glp.gate.activation", "identity") not in (
                "identity", "sigmoid", "relu"):
            raise GlpV5Error("unknown gate activation")
        if meta.get("glp.gate.scope", "token") != "token":
            raise GlpV5Error("linear gate requires scope=token")
        if "glp.gate.hard" in meta:
            raise GlpV5Error("hard is defined for posterior only")
        for layer, direction in _direction_layers(tensors):
            suffix = ".%d" % direction if direction else ""
            for prefix in ("gate.w.", "gate.b."):
                if "%s%d%s" % (prefix, layer, suffix) not in tensors:
                    raise GlpV5Error("linear gate is missing %s%d%s" %
                                     (prefix, layer, suffix))
    if gate == "posterior":
        if meta.get("glp.gate.scope", "token") != "dimension":
            raise GlpV5Error("posterior gate requires scope=dimension")
        if meta.get("glp.gate.hard", "0") not in ("0", "1"):
            raise GlpV5Error("unknown hard value")
        if "glp.gate.activation" in meta:
            raise GlpV5Error("activation is defined for linear only")
        for layer, direction in _direction_layers(tensors):
            suffix = ".%d" % direction if direction else ""
            for prefix in ("gate.mask.", "gate.mu_pos.", "gate.mu_neg.",
                           "gate.sigma_pos.", "gate.sigma_neg."):
                if "%s%d%s" % (prefix, layer, suffix) not in tensors:
                    raise GlpV5Error("posterior gate is missing %s%d%s" %
                                     (prefix, layer, suffix))

    if mode == "set":
        if meta.get("glp.clamp") not in (None, "none"):
            raise GlpV5Error("set does not combine with clamp")
        if _has(tensors, "probe.") or "glp.layer_biases" in meta:
            raise GlpV5Error("set does not combine with probes or biases")
        for layer, direction in _direction_layers(tensors):
            suffix = ".%d" % direction if direction else ""
            for prefix in ("target.pos.", "target.neg."):
                if "%s%d%s" % (prefix, layer, suffix) not in tensors:
                    raise GlpV5Error("set is missing %s%d%s" %
                                     (prefix, layer, suffix))

    if mode == "basis":
        if meta.get("glp.clamp") not in (None, "none"):
            raise GlpV5Error("basis does not combine with clamp")
        if _has(tensors, "probe.") or "glp.layer_biases" in meta:
            raise GlpV5Error("basis does not combine with probes or biases")
        if "glp.rank" not in meta:
            raise GlpV5Error("basis requires glp.rank")
        rank = int(meta["glp.rank"])
        layers = sorted({_ints(name)[0] for name in tensors
                         if name.startswith("basis.Q.")})
        if not layers:
            raise GlpV5Error("basis has no basis.Q tensors")
        for layer in layers:
            for j in range(rank):
                if "basis.Q.%d.%d" % (layer, j) not in tensors:
                    raise GlpV5Error("basis is missing Q.%d.%d" % (layer, j))
            for name in ("basis.V.%d" % layer, "basis.target.pos.%d" % layer,
                         "basis.target.neg.%d" % layer):
                if name not in tensors:
                    raise GlpV5Error("basis is missing %s" % name)

    if mode in ("add", "project", "set") and _has(tensors, "basis."):
        raise GlpV5Error("basis tensors outside mode=basis")
    if mode in ("add", "project", "basis") and _has(tensors, "target."):
        raise GlpV5Error("target tensors outside mode=set")
    if mode not in ("project", "basis") and _has(tensors, "center."):
        raise GlpV5Error("center tensors outside project or basis")

    if meta.get("glp.hook_point") == "logits_post_norm" and mode != "project":
        raise GlpV5Error("logits_post_norm is defined for project only")

    if meta.get("glp.clamp") == "relu":
        if not _scales_positive(meta):
            raise GlpV5Error("relu requires positive scales")
        if float(meta.get("glp.alpha_default", 1.0)) < 0.0:
            raise GlpV5Error("relu requires a non-negative alpha_default")
        if gate == "linear" and meta.get(
                "glp.gate.activation", "identity") not in ("sigmoid", "relu"):
            raise GlpV5Error("relu requires a non-negative gate activation")
