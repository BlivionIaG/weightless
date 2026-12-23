# GLP v5 — proposed: anchoring, conditioning, composition

| Field | Value |
|---|---|
| Status | Draft for review. Not the current format. |
| Base | GLP v4 ([`docs/spec/GLP.md`](GLP.md)) |
| Version | `glp.spec_version = 5` |
| Scope | centered ablation, parameterized steering, input-dependent gates, basis composition, an optional logits site, provenance fields |

Normative keywords **MUST**, **MUST NOT**, **SHOULD** are used as in RFC 2119.

v5 is additive. A v5 file that carries none of the keys below applies exactly
as v4; a v5 reader **MUST** implement v1–v4. A reader that does not implement
v5 **MUST** reject `glp.spec_version = 5`, as v4 readers already do.

## 0. What v5 adds, and why

GLP v1–v4 specify *which direction* to edit: add, orthogonal project, oblique
project, one-sided clamp, rank-k, per-layer/direction scales. They do not
specify four things that 2026 work made first-class:

1. **Where the edit is anchored.** `project` measures `h·u` from the origin.
   When the benign mean has a component along `u`, that component is removed
   too, which under-fires the edit or collapses the stream. Centered Ablation
   gives the closed-form fix ([§2](#2-centered-ablation-mode--project)).
2. **What strength means.** `add` multiplies an arbitrary vector. `set` makes
   strength a coordinate on a measured interval: `α = -1` is the negative
   anchor, `α = +1` the positive anchor, and the operation is idempotent
   ([§3](#3-parameterized-steering-mode--set)).
3. **When and how much to apply.** `add`/`project` use one α for every token.
   v5 adds memoryless gates that scale α from the current hidden state
   ([§5](#5-gates)).
4. **How to compose traits.** v4 rule 6 forbids merging projections because
   the result is undefined. v5 defines a single orthogonal basis transform
   with per-attribute coordinates, which is order-independent
   ([§4](#4-basis-composition-mode--basis)).

The optional logits site ([§6](#6-optional-logits-site)) makes last-layer
ablation a logit bias instead of a residual-stream edit. Provenance fields
([§7](#7-provenance)) record how the vector was produced; they never change
apply behavior.

Every addition is static file data. No v5 mode requires a model or a network
at inference beyond the tensors the reader already has.

## 1. Versioning

- Every v5 file **MUST** carry `glp.spec_version = 5`.
- `glp.mode` **MUST** be one of `add`, `project`, `set`, `basis`. Any other
  value is fatal.
- A key or tensor introduced in this document **MUST** be rejected when
  `glp.spec_version < 5`. Ignoring it changes the intervention, which is the
  failure the v4 conformance rules exist to prevent.
- A v5 file with no v5 key or tensor **MUST** apply identically to v4.
- `clamp`, `probe.*`, `stream_convention`, and `layer_biases` keep their v4
  semantics. `clamp` is defined for `project` only; a v5 file that combines
  `clamp` with `set` or `basis` **MUST** be rejected.

## 2. Centered ablation (`mode = project`)

### 2.1 Tensor

| Name | Shape | Meaning |
|---|---|---|
| `center.<N>` | `width`, F32 | Benign common mode for layer `N`. Optional per layer. |

`center.<N>` is not a direction. It is excluded from the unit-norm and
orthonormality checks, and it **MUST** be finite with `c·c > 0`.

If `center.<N>` is absent, layer `N` uses v4 uncentered projection. A file may
center some layers and not others.

### 2.2 Apply

```
c    = center.<N>
u_c  = unit(u - (u·c / (c·c)) c)
h    = h - alpha * (h·u_c) * u_c
```

`u` is the shipped direction (`direction.<N>` or `direction.<N>.<j>`).
`u_c` is recomputed by the reader from `u` and `c`; it is not stored.

For rank-k, apply each `u_c,j` with its own `alpha_j`, as in v4.

### 2.3 Constraints

- `center.*` with a mode other than `project` or `basis` is fatal.
- `center.<N>` **MUST** have the same width as the directions.
- Under `clamp = relu`, the read is `h·u_c`; the effective-alpha sign rule
  ([§8](#8-corrections-carried-into-v5)) applies.
- `glp.diagnostics` may record `omega`, `eta`, and `beta` per layer
  ([§7](#7-provenance)). They are informational; readers **MUST NOT** gate on
  them.

## 3. Parameterized steering (`mode = set`)

### 3.1 Tensors

| Name | Shape | Meaning |
|---|---|---|
| `target.pos.<N>[.j]` | `width`, F32 | Positive anchor `a` for the coordinate along `u`. |
| `target.neg.<N>[.j]` | `width`, F32 | Negative anchor `b`. |

The `[.j]` suffix follows the direction naming rule: `target.pos.<N>` is
direction 0, `target.pos.<N>.<j>` is direction `j` for `j = 1..k-1`.

Both anchors **MUST** be present for every direction used by the file. A
missing anchor is fatal; there is no fallback to `add`.

### 3.2 Apply

With `alpha` in `[-1, 1]`:

```
t(alpha) = ((1 + alpha) / 2) * a + ((1 - alpha) / 2) * b
h        = h + (t(alpha) - h·u) * u
```

For an orthonormal rank-k basis, apply the coordinates simultaneously:

```
h = h + sum_j (t_j(alpha_j) - h·u_j) * u_j
```

`a` and `b` are the measured steerable interval along `u` (for example, the
per-layer projection quantiles of the positive and negative contrast). The
reader does not normalize them.

### 3.3 Constraints

- `alpha` **MUST** be in `[-1, 1]`; values outside are a configuration error,
  not a silent clamp. A reader **MUST** reject them.
- The effective alpha is
  `alpha_default * dir_scales[j] * layer_scales[L] * gate(h)`; the product
  **MUST** remain in `[-1, 1]`.
- `set` is idempotent: applying it twice with the same alpha yields the same
  hidden state (within F32 rounding).
- `set` **MUST NOT** carry `clamp`, `probe.*`, or `layer_biases`.
- `set` **MUST NOT** carry `glp.gate = posterior` ([§5](#5-gates)).

## 4. Basis composition (`mode = basis`)

### 4.1 Tensors

| Name | Shape | Meaning |
|---|---|---|
| `basis.Q.<N>.<j>` | `width`, F32 | Column `j` of the orthonormal basis `Q` (`j = 0..k-1`). |
| `basis.V.<N>` | `k*k`, F32 | Row-major `k x k` matrix `V`. |
| `basis.target.pos.<N>` | `k`, F32 | Positive anchors in basis coordinates. |
| `basis.target.neg.<N>` | `k`, F32 | Negative anchors in basis coordinates. |
| `center.<N>` | `width`, F32 | Optional. Centers `h` before the transform. |

`glp.rank` **MUST** equal `k`. `Q` **MUST** be orthonormal within the v4
tolerance (`1e-3` in float64 after reading the F32 tensors). `V` **MUST** be
invertible.

### 4.2 Apply

```
xc    = h - c                      # if center.<N> is present, else h
q_j   = xc · Q_j                   # k coordinates
r     = xc - sum_j q_j * Q_j
z     = V^{-1} q
z'_j  = ((1 + alpha_j) / 2) * a_j + ((1 - alpha_j) / 2) * b_j
h'    = c + r + sum_j (V z')_j * Q_j
```

`a` and `b` are `basis.target.pos/neg`; `alpha_j` is the effective alpha for
attribute `j`. `V^{-1}` is computed by the reader (Gaussian elimination is
sufficient for the small `k` the format allows).

### 4.3 Constraints

- The transform **MUST** be applied once, simultaneously. A reader **MUST NOT**
  apply attributes sequentially when `V` is not the identity: the result
  depends on order, and the file's hash does not cover that choice.
- `basis.*` with `mode != basis` is fatal; `mode = basis` without `Q`, `V`,
  and both target vectors for every layer is fatal.
- `basis` **MUST NOT** carry `clamp`, `probe.*`, `layer_biases`, or
  `glp.gate = posterior`.
- `center.<N>` follows [§2.3](#23-constraints). The basis transform is applied
  to the centered state and the center is added back.
- `alpha_j` **MUST** be in `[-1, 1]` after the effective-alpha product.

## 5. Gates

A gate scales the effective alpha from the current hidden state. v5 defines
two memoryless gates. A history-dependent gate (`budget`) is reserved and
**MUST** be rejected by a v5 reader ([§5.4](#54-reserved-budget)).

### 5.1 Keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `glp.gate` | string | `none` | `none`, `linear`, or `posterior`. |
| `glp.gate.scope` | string | `token` | `token` (linear) or `dimension` (posterior). |
| `glp.gate.phase` | string | `both` | `prefill`, `decode`, or `both`. |
| `glp.gate.activation` | string | `identity` | `identity`, `sigmoid`, or `relu` (linear only). |
| `glp.gate.hard` | uint32 | `0` | `0` = soft sigmoid, `1` = threshold at the decision boundary (posterior only). |

`gate.*` tensors with `glp.gate = none` are fatal. An unknown gate, scope,
phase, activation, or `hard` value is fatal.

### 5.2 Linear gate

Tensors: `gate.w.<N>.<j>` (`width`, F32), `gate.b.<N>.<j>` (`1`, F32).

```
g       = w·h + b
g       = activation(g)
alpha_e = alpha * g
```

`alpha_e` scales the mode's operation (add, project, set, or basis). Under
`clamp = relu`, `glp.gate.activation` **MUST** be `sigmoid` or `relu`;
`identity` is fatal because a negative `g` would invert the half-space. The
effective alpha is non-negative; `g = 0` is a no-op, not a sign flip.

### 5.3 Posterior gate (dimension)

Tensors per layer and direction: `gate.mask.<N>.<j>`, `gate.mu_pos.<N>.<j>`,
`gate.mu_neg.<N>.<j>`, `gate.sigma_pos.<N>.<j>`, `gate.sigma_neg.<N>.<j>`,
each `width`, F32.

```
lr_d = log N(h_d; mu_pos_d, sigma_pos_d) - log N(h_d; mu_neg_d, sigma_neg_d)
g_d  = sigmoid(lr_d)            if hard = 0
g_d  = 1 if lr_d > 0 else 0     if hard = 1
g_d  = 0                        if mask_d = 0
h_d  = h_d + alpha * g_d * u_d          (mode = add only)
```

`mask_d = 0` disables the dimension. `sigma` **MUST** be `> 0`. For rank-k,
sum the per-direction terms at each dimension.

The posterior gate is defined for `mode = add` only. `project`, `set`, and
`basis` with a posterior gate **MUST** be rejected: a masked projection is not
a projection and a masked coordinate set is not a coordinate set.

### 5.4 Reserved: budget

`glp.gate = budget` is reserved for a future revision. A v5 reader **MUST**
reject it. The reason is state: a per-token budget or trajectory gate depends
on generated tokens, so it changes the prefix-cache salt and the batch
independence contract. v5 keeps gates memoryless, so the v4 cache salt (file
hash + alpha) remains sufficient.

### 5.5 Order of operations

1. Read `h·u` (or `h·u_c` for centered projection).
2. Apply `clamp` if present (project only).
3. Compute `g` and `alpha_e = alpha * g` (if a gate is present).
4. Write the mode's update with `alpha_e`.

`phase = prefill` applies only while the sequence is in prefill;
`phase = decode` applies only during decode; `both` applies in both. A reader
that cannot distinguish the phases **MUST** reject a file that sets `phase`
to anything other than `both`.

## 6. Optional logits site

`glp.hook_point = logits_post_norm` applies the direction to the output logits
instead of the residual stream. It is valid for `mode = project` only.

```
footprint = W_U (g_final ⊙ u)
logits    = logits - alpha * (h · u) * footprint
```

`h` is the residual-stream state the direction is defined in (the input to the
final norm), `g_final` the final norm gain, and `W_U` the unembedding matrix.
The footprint is the linearized effect of the residual edit on the logits. For
rank-k, sum the per-direction terms.

A reader that cannot expose `W_U` and `g_final` **MUST** reject
`logits_post_norm`. The site does not modify `h` and has no KV-cache effect;
the prefix-cache salt still includes the file identity and alpha.

## 7. Provenance

These keys are informational. Readers **MUST NOT** change apply behavior based
on them; inspect tooling **SHOULD** display them.

| Key | Type | Meaning |
|---|---|---|
| `glp.contrast_kind` | string | `demonstration` or `instruction`. Producers **SHOULD** use demonstration pairs; they outperform instruction-only contrasts. |
| `glp.capture_sha256` | string | Hex SHA-256 over a canonical manifest of the capture corpus, tokenizer, layer span, and hook. |
| `glp.estimator` | string | `diffmean`, `leace`, `pca`, `lda`, `sae`, or `other:<name>`. |
| `glp.diagnostics` | string | Comma list of `L:omega=..,eta=..,beta=..,margin=..,norm=..`. |
| `glp.language_pair` | string | BCP-47 pair for language vectors, for example `en-fr`. |
| `glp.validation_json` | string | JSON object with suites and metrics. `glp.validation` remains the human-readable string. |

`glp.orientation_margin` **MUST** be measured on the read probe (`w`) for
oblique files, not on `d̂` ([§8](#8-corrections-carried-into-v5)).

## 8. Corrections carried into v5

These close silent-wrong paths in v4. They apply to v5 files; v4 files keep
v4 behavior until a v4.1 revision.

1. **Sign under `relu`.** With `clamp = relu`, every effective alpha **MUST**
   be `>= 0`, `alpha_default` **MUST** be `>= 0`, and every `dir_scales` and
   `layer_scales` entry **MUST** be `> 0`. A negative multiplier inverts the
   half-space the orientation rules exist to protect; a zero effective alpha
   is a no-op. A reader **MUST** reject the file otherwise.
2. **Margin on the read probe.** Under oblique projection the half-space is
   decided by `w`, so `glp.orientation_margin` **MUST** be
   `E[w·h_pos] - E[w·h_neg]`, not `E[d̂·h_pos] - E[d̂·h_neg]`.
3. **Thresholds are not implicit.** `glp.clamp_tau` and `glp.layer_taus` are
   reserved. A v5 reader **MUST** reject them; a reader that implements relu
   without the threshold would over-steer relative to the file's intent.
4. **Fold site convention.** At `hc_fold_pre_engram`, `glp.stream_convention`
   **MUST** be absent or `mean`. `single`, `per_stream`, and `concat` are
   undefined at a fold site and **MUST** be rejected.
5. **Hash order is numeric.** Tensor order is by integer `(layer, direction)`,
   never lexicographic: `direction.2` precedes `direction.10`.

## 9. Hashing

For `glp.spec_version = 5`, `glp.content_sha256` is the SHA-256 of the
concatenation of the present tensor payloads in this group order:

1. `direction.*`
2. `probe.*`
3. `center.*`
4. `target.*` (set mode)
5. `basis.*` (including `basis.target.*`)
6. `gate.*`

Within a group, sort numerically by `(layer, direction index, name)`. Payloads
are raw little-endian F32 bytes. Only present tensors are hashed. A v5 file
with no v5 tensors hashes exactly as it did under v4.

An orphan tensor is fatal: `center.*` without `project`/`basis`, `target.*`
without `set`, `basis.*` without `basis`, or `gate.*` without `glp.gate`.

## 10. Conformance rules

| Rule | Requirement |
|---|---|
| v5-1 | `glp.spec_version = 5` for any v5 key or tensor. |
| v5-2 | Reject v5 keys/tensors in files with `spec_version < 5`. |
| v5-3 | `set`: both anchors per direction, `alpha` in `[-1,1]`, no clamp/probe/layer_biases, idempotent. |
| v5-4 | `basis`: `Q` orthonormal, `V` invertible, `rank = k`, simultaneous transform, no clamp/probe/layer_biases. |
| v5-5 | `project` + `center`: width match, `c·c > 0`, `u_c` recomputed, center excluded from orthonormality. |
| v5-6 | Gates: known type/scope/phase/activation; `budget` rejected; posterior only for `add`; tensor shapes match. |
| v5-7 | `logits_post_norm`: `project` only; reject if `W_U` or the final gain is unavailable. |
| v5-8 | Under `relu`: effective alpha `>= 0`, `alpha_default >= 0`, all scale entries `> 0`; linear gates use `sigmoid` or `relu`. |
| v5-9 | `orientation_margin` measured on the read probe. |
| v5-10 | Hash order is numeric and grouped as in §9. |
| v5-11 | v5 gates are memoryless; the v4 cache salt (file hash + alpha) is sufficient. |
| v5-12 | Provenance keys never change apply behavior. |

## 11. Reference and validation

`tools/glp_v5_reference.py` implements the equations above in float64 and
`tests/test_glp_v5_reference.py` checks the algebraic claims:

- centered projection preserves the benign common mode and removes only the
  orthogonal component;
- `set` reaches the target coordinate and is idempotent;
- `basis` is invariant under attribute permutation and reconstructs exactly
  when the coordinates are unchanged;
- the logits site equals the residual edit under a linear final norm;
- linear and posterior gates change only the dimensions and coefficients they
  claim to;
- hash ordering is numeric.

Behavioral claims (delivery, KL, tool-call rates) are cited in §12 and are not
re-measured by these tests.

## 12. Evidence (non-normative)

| Source | What v5 takes |
|---|---|
| Centered Ablation, [arXiv:2611.20148](https://arxiv.org/abs/2611.20148) (2026-11) | `center.<N>` and the `u_c` formula; the `omega`/`eta`/`beta` diagnostics. |
| Parameterized steering and steerable interval, [arXiv:2610.37517](https://arxiv.org/abs/2610.37517) (2026-10) | `mode = set`, anchors `a`/`b`, `alpha` in `[-1,1]`, idempotence. |
| CLAS, [arXiv:2604.24693](https://arxiv.org/abs/2604.24693) (2026-04); contextual gates, [arXiv:2610.24906](https://arxiv.org/abs/2610.24906) (2026-10) | `gate = linear`, per-layer `w`/`b`; joint gates for composition. |
| GAPS, [arXiv:2609.01878](https://arxiv.org/abs/2609.01878) (2026-09) | `gate = posterior`, per-dimension mask and Gaussian likelihood ratio. |
| Orthogonal and parameterized multi-attribute steering, [arXiv:2610.37517](https://arxiv.org/abs/2610.37517) (2026-10) | The orthogonal basis composition and per-attribute coordinates. |
| ORBIT, [arXiv:2606.22357](https://arxiv.org/abs/2606.22357) (2026-06) | Norm-preserving rotation; deferred to a basis flag (§13). |
| CLaS-Bench, [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1086/); Steering the Language Axis, [arXiv:2608.12334](https://arxiv.org/abs/2608.12334) (2026-06) | `language_pair`, per-layer span and scales, no universal layer. |
| Activation Steering Is a Data Problem, [arXiv:2612.08429](https://arxiv.org/abs/2612.08429) (2026-12) | `contrast_kind = demonstration`, `capture_sha256`. |
| Multi-category refusal, [arXiv:2602.02132](https://arxiv.org/abs/2602.02132) (2026-02); concept cones, [arXiv:2502.17420](https://arxiv.org/abs/2502.17420) (2025) | Rank-k probes remain the ablation primitive; per-category selection is not a v5 mode. |

## 13. Open questions

- **Budget / trajectory gates.** Deferred because they are history-dependent
  and change the cache salt. A v5.1 revision needs a state contract and a
  batch-independence rule.
- **Rotation.** ORBIT's norm-preserving rotation is a flag on `basis`; it is
  deferred until the basis mode has implementations.
- **SAE features and external providers.** Feature-level steering and learned
  fields (SVF, flow/diffusion steering) need a model at inference. They are
  out of scope for a static container; a future `glp.provider` would have to
  name an external module and hash it.
- **Per-head scope.** All v5 sites are residual-stream or logits. Per-head
  edits need a site-addressing scheme and a capability check.
- **Logits footprint size.** A `V x width` footprint is large for a 128k
  vocabulary. A reader-side computation is specified; storing a precomputed
  footprint is a separate size trade-off.
