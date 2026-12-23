"""Float64 reference for the GLP v5 proposal.

This module is not a GGUF reader. It implements the equations in
``docs/spec/GLP-v5.md`` so the normative text, the conformance checks, and the
property tests use one definition.

Only the Python standard library is used.
"""
import hashlib
import math
import re
import struct
from typing import Dict, Iterable, List, Optional, Sequence

Vec = Sequence[float]
Mat = Sequence[Sequence[float]]


class GlpV5Error(ValueError):
    """A file, tensor, or runtime value violates the v5 contract."""


_TENSOR_PATTERNS = (
    r"^direction\.[0-9]+(?:\.[0-9]+)?$",
    r"^probe\.[0-9]+(?:\.[0-9]+)?$",
    r"^target\.(?:pos|neg)\.[0-9]+(?:\.[0-9]+)?$",
    r"^basis\.Q\.[0-9]+\.[0-9]+$",
    r"^basis\.V\.[0-9]+$",
    r"^basis\.mix\.[0-9]+$",
    r"^basis\.target\.(?:pos|neg)\.[0-9]+$",
    r"^gate\.(?:w|b|mask|mu_trigger|mu_base|sigma_trigger|sigma_base)"
    r"\.[0-9]+(?:\.[0-9]+)?$",
)


def _check_len(a: Vec, b: Vec) -> None:
    if len(a) != len(b):
        raise GlpV5Error("vector length mismatch: %d != %d" % (len(a), len(b)))


def dot(a: Vec, b: Vec) -> float:
    _check_len(a, b)
    return math.fsum(x * y for x, y in zip(a, b))


def norm(a: Vec) -> float:
    return math.sqrt(dot(a, a))


def unit(a: Vec) -> List[float]:
    if any(not math.isfinite(x) for x in a):
        raise GlpV5Error("non-finite vector")
    n = norm(a)
    if not (n > 0.0):
        raise GlpV5Error("zero vector")
    return [x / n for x in a]


def sub(a: Vec, b: Vec) -> List[float]:
    _check_len(a, b)
    return [x - y for x, y in zip(a, b)]


def add_scaled(s: float, x: Vec, y: Vec) -> List[float]:
    """Return x + s*y. The name states the operation, not the BLAS order."""
    _check_len(x, y)
    return [xi + s * yi for xi, yi in zip(x, y)]


def scaled(a: Vec, s: float) -> List[float]:
    return [x * s for x in a]


def is_orthonormal(columns: Sequence[Vec], tol: float = 1e-3) -> bool:
    if not columns:
        return False
    width = len(columns[0])
    for col in columns:
        if len(col) != width:
            return False
        if any(not math.isfinite(x) for x in col):
            return False
    for i, a in enumerate(columns):
        for j, b in enumerate(columns):
            want = 1.0 if i == j else 0.0
            if not (abs(dot(a, b) - want) <= tol):
                return False
    return True


def solve(a: Mat, b: Vec) -> List[float]:
    """Gaussian elimination with partial pivoting; k is small."""
    n = len(a)
    if len(b) != n or any(len(row) != n for row in a):
        raise GlpV5Error("matrix shape mismatch")
    if any(not math.isfinite(x) for row in a for x in row) or \
            any(not math.isfinite(x) for x in b):
        raise GlpV5Error("non-finite matrix or vector")
    m = [list(row) + [b[i]] for i, row in enumerate(a)]
    scale = max((abs(x) for row in a for x in row), default=0.0)
    tol = 1e-12 * scale
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if not (abs(m[pivot][col]) > tol):
            raise GlpV5Error("singular matrix")
        m[col], m[pivot] = m[pivot], m[col]
        pv = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= pv
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f == 0.0:
                continue
            for j in range(col, n + 1):
                m[r][j] -= f * m[col][j]
    return [m[i][n] for i in range(n)]


def condition_inf(a: Mat) -> float:
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise GlpV5Error("matrix shape mismatch")
    if any(not math.isfinite(x) for row in a for x in row):
        raise GlpV5Error("non-finite matrix")
    inv_cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        inv_cols.append(solve(a, e))
    inv = [[inv_cols[j][i] for j in range(n)] for i in range(n)]
    norm_a = max(sum(abs(x) for x in row) for row in a)
    norm_inv = max(sum(abs(x) for x in row) for row in inv)
    return norm_a * norm_inv


def set_coordinate(h: Vec, u: Vec, a: float, b: float,
                   alpha: float) -> List[float]:
    """Set the coordinate h·u to the anchor map t(alpha)."""
    if any(not math.isfinite(x) for x in list(h) + list(u)):
        raise GlpV5Error("non-finite hidden state or direction")
    if not is_orthonormal([u]):
        raise GlpV5Error("set direction is not unit norm")
    if not all(math.isfinite(x) for x in (a, b, alpha)):
        raise GlpV5Error("non-finite anchor or alpha")
    if not -1.0 <= alpha <= 1.0:
        raise GlpV5Error("alpha outside [-1, 1]")
    u = unit(u)
    _check_len(h, u)
    t = ((1.0 + alpha) / 2.0) * a + ((1.0 - alpha) / 2.0) * b
    return add_scaled(t - dot(h, u), h, u)


def set_rank(h: Vec, us: Sequence[Vec], a: Sequence[float],
             b: Sequence[float], alphas: Sequence[float]) -> List[float]:
    """Simultaneous rank-k coordinate set on an orthonormal basis."""
    if not is_orthonormal(us):
        raise GlpV5Error("set rank-k directions are not orthonormal")
    if not (len(us) == len(a) == len(b) == len(alphas)):
        raise GlpV5Error("rank-k argument length mismatch")
    if any(not math.isfinite(x) for x in list(a) + list(b) + list(alphas)):
        raise GlpV5Error("non-finite anchor or alpha")
    if any(not -1.0 <= al <= 1.0 for al in alphas):
        raise GlpV5Error("alpha outside [-1, 1]")
    us = [unit(u) for u in us]
    _check_len(h, us[0])
    if any(not math.isfinite(x) for x in h):
        raise GlpV5Error("non-finite hidden state")
    q = [dot(h, u) for u in us]
    t = [((1.0 + al) / 2.0) * aj + ((1.0 - al) / 2.0) * bj
         for aj, bj, al in zip(a, b, alphas)]
    gram = [[dot(ui, uj) for uj in us] for ui in us]
    delta = solve(gram, [tj - qj for tj, qj in zip(t, q)])
    out = list(h)
    for di, u in zip(delta, us):
        out = add_scaled(di, out, u)
    return out


def basis_apply(h: Vec, Q: Sequence[Vec], V: Optional[Mat],
                a: Sequence[float], b: Sequence[float],
                alphas: Sequence[float],
                mix: Optional[Sequence[float]] = None) -> List[float]:
    """One simultaneous orthogonal-basis transform.

    Q is a list of k orthonormal columns. V is an optional k x k row-major
    matrix mapping attribute coordinates to basis coordinates (`q = V z`):
    V[i][j] is the weight of attribute j in basis coordinate i. mix defaults
    to all ones; mix[j] = 0 preserves attribute j.
    """
    k = len(Q)
    if k == 0:
        raise GlpV5Error("empty basis")
    if not is_orthonormal(Q):
        raise GlpV5Error("Q is not orthonormal")
    if not (len(a) == len(b) == len(alphas) == k):
        raise GlpV5Error("basis argument length mismatch")
    if any(not -1.0 <= al <= 1.0 for al in alphas):
        raise GlpV5Error("alpha outside [-1, 1]")
    if mix is None:
        mix = [1.0] * k
    if len(mix) != k or any(not math.isfinite(m) or not 0.0 <= m <= 1.0
                            for m in mix):
        raise GlpV5Error("mix outside [0, 1]")
    if any(not math.isfinite(x) for x in list(h) + list(a) + list(b) +
           list(alphas)):
        raise GlpV5Error("non-finite input")
    if V is None:
        V = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    if len(V) != k or any(len(row) != k for row in V):
        raise GlpV5Error("V shape mismatch")
    if not (condition_inf(V) <= 1e4):
        raise GlpV5Error("V is ill-conditioned")

    q = [dot(h, col) for col in Q]
    r = list(h)
    for qj, col in zip(q, Q):
        r = add_scaled(-qj, r, col)
    z = solve(V, q)
    zp = [(1.0 - m) * zj + m * (((1.0 + al) / 2.0) * aj +
                                ((1.0 - al) / 2.0) * bj)
          for zj, m, aj, bj, al in zip(z, mix, a, b, alphas)]
    y = [dot(row, zp) for row in V]
    out = list(r)
    for yj, col in zip(y, Q):
        out = add_scaled(yj, out, col)
    return out


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def gate_linear(h: Vec, w: Vec, b: float,
                activation: str = "identity") -> float:
    _check_len(h, w)
    if any(not math.isfinite(x) for x in list(h) + list(w) + [b]):
        raise GlpV5Error("non-finite gate input")
    g = dot(h, w) + b
    if activation == "identity":
        return g
    if activation == "sigmoid":
        return _sigmoid(g)
    if activation == "relu":
        return max(0.0, g)
    raise GlpV5Error("unknown activation %s" % activation)


def _logpdf(x: float, mu: float, sigma: float) -> float:
    if not all(math.isfinite(v) for v in (x, mu, sigma)):
        raise GlpV5Error("non-finite Gaussian parameter")
    if not (sigma > 0.0):
        raise GlpV5Error("sigma must be positive")
    z = (x - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def gate_posterior(h: Vec, mask: Vec, mu_trigger: Vec, mu_base: Vec,
                   sigma_trigger: Vec, sigma_base: Vec,
                   hard: bool = False) -> List[float]:
    _check_len(h, mask)
    for vec in (mu_trigger, mu_base, sigma_trigger, sigma_base):
        _check_len(h, vec)
    out = []
    for hd, m, mt, mb, st, sb in zip(h, mask, mu_trigger, mu_base,
                                     sigma_trigger, sigma_base):
        if not all(math.isfinite(x) for x in (hd, mt, mb, st, sb)):
            raise GlpV5Error("non-finite posterior gate input")
        if m not in (0.0, 1.0):
            raise GlpV5Error("mask must be 0 or 1")
        if not (st > 0.0) or not (sb > 0.0):
            raise GlpV5Error("sigma must be positive")
        if m == 0.0:
            out.append(0.0)
            continue
        lr = _logpdf(hd, mt, st) - _logpdf(hd, mb, sb)
        out.append((1.0 if lr > 0.0 else 0.0) if hard else _sigmoid(lr))
    return out


def gated_add(h: Vec, u: Vec, alpha: float, g: Vec) -> List[float]:
    _check_len(h, u)
    _check_len(h, g)
    return [hd + alpha * gd * ud for hd, gd, ud in zip(h, g, u)]


# ---------------------------------------------------------------------------
# Canonical hashing
# ---------------------------------------------------------------------------

_GROUPS = ("direction.", "probe.", "target.", "basis.", "gate.")


def _ints(name: str) -> List[int]:
    return [int(part) for part in name.split(".")
            if part.isascii() and part.isdigit()]


def _group(name: str) -> int:
    for i, prefix in enumerate(_GROUPS):
        if name.startswith(prefix):
            return i
    return len(_GROUPS)


def canonical_order(names: Iterable[str]) -> List[str]:
    """v5 group order; absent direction index is 0, or -1 for basis."""
    def key(name: str):
        group = _group(name)
        ints = _ints(name)
        layer = ints[0] if ints else -1
        if group == 3:  # basis
            index = ints[1] if len(ints) > 1 else -1
        else:
            index = ints[1] if len(ints) > 1 else 0
        return (group, layer, index, name)
    return sorted(names, key=key)


def content_sha256(tensors: Dict[str, Vec]) -> str:
    h = hashlib.sha256()
    for name in canonical_order(tensors.keys()):
        for value in tensors[name]:
            h.update(struct.pack("<f", float(value)))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Mechanical conformance checks
# ---------------------------------------------------------------------------

_V5_SEMANTIC_KEYS = {
    "glp.enabled", "glp.gate", "glp.gate.activation", "glp.gate.hard",
}
_V5_REJECTED_KEYS = {
    "glp.gate.phase", "glp.gate.scope", "glp.clamp_tau", "glp.layer_taus",
}
_INFO_KEYS = {
    "glp.centered", "glp.contrast_kind", "glp.capture_sha256",
    "glp.estimator", "glp.diagnostics", "glp.language_pair",
    "glp.validation_json",
}
_HOOKS = {
    "ffn_out_pre_residual", "attn_out_pre_residual",
    "residual_stream_post_layer", "hc_fold_pre_engram",
}


def _has(tensors: Iterable[str], prefix: str) -> bool:
    return any(name.startswith(prefix) for name in tensors)


def _is_v5_tensor(name: str) -> bool:
    return name.startswith(("target.", "basis.", "gate.", "center."))


def _bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("true", "1", 1, "True"):
        return True
    if value in ("false", "0", 0, "False"):
        return False
    raise GlpV5Error("expected a bool, got %r" % (value,))


def _direction_layers(tensors: Iterable[str]):
    out = []
    for name in tensors:
        if not name.startswith("direction."):
            continue
        ints = _ints(name)
        if not ints:
            continue
        out.append((ints[0], ints[1] if len(ints) > 1 else 0))
    return out


def _finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise GlpV5Error("%s is not a number" % label)
    if not math.isfinite(number):
        raise GlpV5Error("%s is not finite" % label)
    return number


def _scales_syntax(meta: Dict[str, str]) -> None:
    for item in meta.get("glp.dir_scales", "").split(","):
        item = item.strip()
        if item:
            _finite(item, "dir_scales")
    for item in meta.get("glp.layer_scales", "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise GlpV5Error("layer_scales entry has no ':'")
        _finite(item.split(":", 1)[1], "layer_scales")


def _scales_ok(meta: Dict[str, str]) -> bool:
    _scales_syntax(meta)
    for item in meta.get("glp.dir_scales", "").split(","):
        item = item.strip()
        if item and _finite(item, "dir_scales") < 0.0:
            return False
    for item in meta.get("glp.layer_scales", "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise GlpV5Error("layer_scales entry has no ':'")
        value = _finite(item.split(":", 1)[1], "layer_scales")
        if value < 0.0:
            return False
    return True


def validate(meta: Dict[str, str], tensors: Iterable[str]) -> None:
    """Mechanical v5 checks. Values and shapes are checked by the reader."""
    tensors = list(tensors)
    for name in tensors:
        if not any(re.fullmatch(pattern, name) for pattern in _TENSOR_PATTERNS):
            raise GlpV5Error("malformed tensor name %s" % name)
    if "glp.spec_version" not in meta:
        raise GlpV5Error("glp.spec_version is required")
    try:
        version = int(meta["glp.spec_version"])
    except (TypeError, ValueError):
        raise GlpV5Error("glp.spec_version is not an integer")
    if version < 1 or version > 5:
        raise GlpV5Error("unsupported spec_version %d" % version)

    hook = meta.get("glp.hook_point")
    if hook is not None and hook not in _HOOKS:
        raise GlpV5Error("unknown hook_point %s" % hook)

    if version < 5:
        for key in _V5_SEMANTIC_KEYS:
            if key in meta:
                raise GlpV5Error("%s requires spec_version 5" % key)
        for name in tensors:
            if _is_v5_tensor(name):
                raise GlpV5Error("%s requires spec_version 5" % name)
        if meta.get("glp.mode") in ("set", "basis"):
            raise GlpV5Error("mode %s requires spec_version 5" %
                             meta.get("glp.mode"))
        return

    if "glp.mode" not in meta:
        raise GlpV5Error("glp.mode is required for spec_version 5")
    mode = meta["glp.mode"]
    if mode not in ("add", "project", "set", "basis"):
        raise GlpV5Error("unknown mode %s" % mode)

    for key in _V5_REJECTED_KEYS:
        if key in meta:
            raise GlpV5Error("%s is not a v5 key" % key)
    if _has(tensors, "center."):
        raise GlpV5Error("center.* is not a v5 tensor")
    if hook == "hc_fold_pre_engram":
        convention = meta.get("glp.stream_convention")
        if convention not in (None, "mean"):
            raise GlpV5Error("fold site admits only the mean convention")

    if any(_ints(name) and _ints(name)[0] == 0 for name in tensors):
        if hook != "residual_stream_post_layer":
            raise GlpV5Error("layer 0 requires residual_stream_post_layer")

    if meta.get("glp.clamp") not in (None, "none", "relu"):
        raise GlpV5Error("unknown clamp %r" % meta.get("glp.clamp"))
    _scales_syntax(meta)
    if meta.get("glp.stream_convention") not in (
            None, "single", "mean", "per_stream", "concat"):
        raise GlpV5Error("unknown stream_convention %r" %
                         meta.get("glp.stream_convention"))

    gate = meta.get("glp.gate", "none")
    if gate not in ("none", "linear", "posterior"):
        raise GlpV5Error("unknown or reserved gate %s" % gate)
    if gate == "none":
        if _has(tensors, "gate."):
            raise GlpV5Error("gate tensors without glp.gate")
        if any(key in meta for key in
               ("glp.gate.activation", "glp.gate.hard")):
            raise GlpV5Error("gate subkeys without glp.gate")
    if gate != "none" and mode in ("set", "basis"):
        raise GlpV5Error("gates are defined for add/project only")
    if gate != "none" and hook == "hc_fold_pre_engram":
        raise GlpV5Error("gates are undefined at a fold site")
    if gate == "linear":
        activation = meta.get("glp.gate.activation", "identity")
        if activation not in ("identity", "sigmoid", "relu"):
            raise GlpV5Error("unknown gate activation")
        if "glp.gate.hard" in meta:
            raise GlpV5Error("hard is defined for posterior only")
        for layer, direction in _direction_layers(tensors):
            suffix = ".%d" % direction if direction else ""
            for prefix in ("gate.w.", "gate.b."):
                if "%s%d%s" % (prefix, layer, suffix) not in tensors:
                    raise GlpV5Error("linear gate is missing %s%d%s" %
                                     (prefix, layer, suffix))
    if gate == "posterior":
        if mode != "add":
            raise GlpV5Error("posterior gate is defined for add only")
        if "glp.gate.activation" in meta:
            raise GlpV5Error("activation is defined for linear only")
        _bool(meta.get("glp.gate.hard", "false"))
        for layer, direction in _direction_layers(tensors):
            suffix = ".%d" % direction if direction else ""
            for prefix in ("gate.mask.", "gate.mu_trigger.",
                           "gate.mu_base.", "gate.sigma_trigger.",
                           "gate.sigma_base."):
                if "%s%d%s" % (prefix, layer, suffix) not in tensors:
                    raise GlpV5Error("posterior gate is missing %s%d%s" %
                                     (prefix, layer, suffix))

    if meta.get("glp.clamp") not in (None, "none") and mode != "project":
        raise GlpV5Error("clamp is defined for project only")
    if (_has(tensors, "probe.") or "glp.layer_biases" in meta) and \
            mode != "project":
        raise GlpV5Error("probes and biases are defined for project only")

    try:
        rank = int(meta.get("glp.rank", 1))
    except (TypeError, ValueError):
        raise GlpV5Error("glp.rank is not an integer")
    if rank < 1:
        raise GlpV5Error("rank must be >= 1")
    if rank > 1 and _bool(meta.get("glp.orthonormal", "false")) is False:
        raise GlpV5Error("rank > 1 requires glp.orthonormal = true")

    if mode == "set":
        if hook == "hc_fold_pre_engram":
            raise GlpV5Error("set is undefined at a fold site")
        if meta.get("glp.stream_convention") not in (None, "mean"):
            raise GlpV5Error("set admits only the mean convention")
        if "glp.dir_scales" in meta or "glp.layer_scales" in meta:
            raise GlpV5Error("set uses alpha_j; scales are not allowed")
        if "glp.alpha_default" in meta:
            ad = _finite(meta["glp.alpha_default"], "alpha_default")
            if not -1.0 <= ad <= 1.0:
                raise GlpV5Error("set alpha_default outside [-1, 1]")
        for layer, direction in _direction_layers(tensors):
            suffix = ".%d" % direction if direction else ""
            for prefix in ("target.pos.", "target.neg."):
                if "%s%d%s" % (prefix, layer, suffix) not in tensors:
                    raise GlpV5Error("set is missing %s%d%s" %
                                     (prefix, layer, suffix))
        if not _direction_layers(tensors):
            raise GlpV5Error("set requires directions")

    if mode == "basis":
        if hook == "hc_fold_pre_engram":
            raise GlpV5Error("basis is undefined at a fold site")
        if meta.get("glp.stream_convention") not in (None, "mean"):
            raise GlpV5Error("basis admits only the mean convention")
        if _has(tensors, "direction."):
            raise GlpV5Error("basis uses basis.Q, not direction.*")
        if "glp.rank" not in meta:
            raise GlpV5Error("basis requires glp.rank")
        if "glp.dir_scales" in meta or "glp.layer_scales" in meta:
            raise GlpV5Error("basis uses alpha_j; scales are not allowed")
        if "glp.alpha_default" in meta:
            ad = _finite(meta["glp.alpha_default"], "alpha_default")
            if not -1.0 <= ad <= 1.0:
                raise GlpV5Error("basis alpha_default outside [-1, 1]")
        if _bool(meta.get("glp.orthonormal", "false")) is False:
            raise GlpV5Error("basis requires glp.orthonormal = true")
        layers = sorted({_ints(name)[0] for name in tensors
                         if name.startswith("basis.Q.") and _ints(name)})
        if not layers:
            raise GlpV5Error("basis has no basis.Q tensors")
        for name in tensors:
            if name.startswith("basis.Q."):
                ints = _ints(name)
                if len(ints) > 1 and ints[1] >= rank:
                    raise GlpV5Error("basis.Q index out of range: %s" % name)
        for layer in layers:
            for j in range(rank):
                if "basis.Q.%d.%d" % (layer, j) not in tensors:
                    raise GlpV5Error("basis is missing Q.%d.%d" % (layer, j))
            for name in ("basis.target.pos.%d" % layer,
                         "basis.target.neg.%d" % layer):
                if name not in tensors:
                    raise GlpV5Error("basis is missing %s" % name)

    if mode != "set" and _has(tensors, "target."):
        raise GlpV5Error("target tensors outside mode=set")
    if mode != "basis" and _has(tensors, "basis."):
        raise GlpV5Error("basis tensors outside mode=basis")

    directions = set(_direction_layers(tensors))
    probes = set()
    basis_layers = set(layers) if mode == "basis" else set()
    by_layer = {}
    for layer, direction in directions:
        by_layer.setdefault(layer, set()).add(direction)
    for layer, present in by_layer.items():
        for direction in range(rank):
            if direction not in present:
                raise GlpV5Error("layer %d is missing direction %d" %
                                 (layer, direction))
    for name in tensors:
        ints = _ints(name)
        layer = ints[0] if ints else -1
        index = ints[1] if len(ints) > 1 else 0
        if name.startswith(("probe.", "target.")) or \
                name.startswith("gate."):
            if len(ints) >= 2 and ints[1] == 0:
                raise GlpV5Error("explicit .0 is not a v5 name: %s" % name)
        if name.startswith("direction."):
            if len(ints) >= 2 and ints[1] == 0:
                raise GlpV5Error("explicit direction component .0: %s" % name)
            if len(ints) >= 2 and ints[1] >= rank:
                raise GlpV5Error("direction index >= rank: %s" % name)
        if name.startswith("probe."):
            probes.add((layer, index))
            if (layer, index) not in directions:
                raise GlpV5Error("probe without direction: %s" % name)
        if name.startswith("target.") and (layer, index) not in directions:
            raise GlpV5Error("target without direction: %s" % name)
        if name.startswith("gate.") and (layer, index) not in directions:
            raise GlpV5Error("gate without direction: %s" % name)
        if name.startswith("basis.Q.") and len(ints) < 2:
            raise GlpV5Error("basis.Q requires a .j suffix: %s" % name)
        if name.startswith(("basis.V.", "basis.mix.", "basis.target.")):
            if len(ints) > 1:
                raise GlpV5Error("per-layer basis tensor has a .j suffix: %s" %
                                 name)
            if layer not in basis_layers:
                raise GlpV5Error("basis tensor without basis.Q layer: %s" %
                                 name)
        if name.startswith("gate."):
            if gate == "linear" and name.startswith(
                    ("gate.mask.", "gate.mu_trigger.", "gate.mu_base.",
                     "gate.sigma_trigger.", "gate.sigma_base.")):
                raise GlpV5Error("posterior gate tensor under linear: %s" % name)
            if gate == "posterior" and name.startswith(("gate.w.", "gate.b.")):
                raise GlpV5Error("linear gate tensor under posterior: %s" % name)
 
    if probes and probes != directions:
        raise GlpV5Error("probe coverage does not match directions")
 
    if meta.get("glp.clamp") == "relu":
        if not _scales_ok(meta):
            raise GlpV5Error("relu requires non-negative scales")
        alpha_default = _finite(meta.get("glp.alpha_default", 1.0),
                                "alpha_default")
        if alpha_default < 0.0:
            raise GlpV5Error("relu requires a non-negative alpha_default")
        if gate == "linear" and meta.get(
                "glp.gate.activation", "identity") not in ("sigmoid", "relu"):
            raise GlpV5Error("relu requires a non-negative gate activation")

    if "glp.alpha_default" in meta:
        _finite(meta["glp.alpha_default"], "alpha_default")
    if "glp.enabled" in meta:
        _bool(meta["glp.enabled"])
