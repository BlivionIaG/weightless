# GLP v5 — proposed: strength coordinates, conditioning, composition

| Field | Value |
|---|---|
| Status | Draft for review. Not the current format. |
| Base | GLP v4 ([`docs/spec/GLP.md`](GLP.md)) |
| Version | `glp.spec_version = 5` |
| Scope | parameterized strength (`set`), correlated multi-attribute composition (`basis`), memoryless gates for `add`/`project`, an off switch, provenance |

Normative keywords **MUST**, **MUST NOT**, **SHOULD** are used as in RFC 2119.

v5 is additive. A v5 file with no v5 semantic key or tensor applies with v4
semantics, except that the fail-closed corrections in §6 apply. A v5 reader
**MUST** implement v1–v4. A reader that does not implement v5 **MUST** reject
`glp.spec_version = 5`.

## 0. What v5 adds

GLP v1–v4 specify *which direction* to edit. They do not specify:

1. **What strength means.** `add` multiplies an arbitrary vector. `set` makes
   strength a coordinate on a measured interval: `α = -1` is the negative
   anchor, `α = +1` the positive anchor, and the operation is idempotent
   (§2).
2. **How to compose correlated attributes.** v4 rule 6 forbids merging
   projections because the result is undefined. `basis` defines one orthogonal
   transform with per-attribute coordinates and an optional per-attribute mix
   (§3).
3. **When to apply.** `add`/`project` use one α for every token. v5 adds
   memoryless gates that scale α from the current hidden state (§4).
4. **How to turn a vector off.** `glp.enabled = false` is a bit-identical
   no-op (§1).

**Ablation note (producer-side, not a v5 key).** Centered Ablation
([arXiv:2611.20148](https://arxiv.org/abs/2611.20148)) is a transformation of
the shipped direction, not a reader operation: project the benign mean `c` out
of `u` at production time and ship
`u_c = unit(u - (u·c / (c·c)) c)` as `direction.*`. A file that did this
**SHOULD** set `glp.centered = true` and record `omega`, `eta`, `beta` in
`glp.diagnostics`. Carrying `c` in the file adds no capability for rank 1 and
breaks rank-k orthonormality; v5 does not define a `center.*` tensor.

**Not in v5:** a logits site, history-dependent (`budget`/trajectory) gates,
per-phase gates, rotation, SAE/provider modes, per-head sites. These need
either a model at inference or a cache-state contract; they are deferred
(§11).

## 1. Common rules

- Every v5 file **MUST** carry `glp.spec_version = 5` and `glp.mode`.
  `glp.mode` **MUST** be one of `add`, `project`, `set`, `basis`.
- A v5 semantic key or tensor **MUST** be rejected when
  `glp.spec_version < 5`. The informational keys in §5 are exempt: they never
  change apply behavior and readers **MUST** ignore unknown ones.
- `glp.rank` **MUST** be `>= 1`. For `rank > 1`, `glp.orthonormal` **MUST** be
  `true` and the directions **MUST** be unit-norm and mutually orthogonal.
  Every layer **MUST** carry components `j = 0..k-1`; a missing component is
  fatal.
- All tensor values, anchors, scales, and gate parameters **MUST** be finite.
  `NaN` or `Inf` is fatal, including on masked posterior dimensions.
- `glp.enabled` is a bool, default `true`. When `false`, the reader **MUST NOT**
  apply the file; the output is bit-identical to the unsteered model. The file
  is still validated. `enabled` is the no-op control for `set` and `basis`.
- v4 rule 10 (`alpha = 0` is a bit-identical no-op) applies to `add` and
  `project`. For `set` and `basis`, α is a coordinate and `α = 0` is the
  midpoint of the anchors, not off; use `glp.enabled = false` for off.
- Layer `0` is expressible only for `hook_point = residual_stream_post_layer`
  (the v4 rule). v5 tensors at layer 0 are invalid elsewhere. Producers
  **SHOULD NOT** emit layer 0. The layer number is not a component suffix:
  `target.pos.0`, `gate.w.0`, and `basis.Q.0.0` are layer-0 names, not
  explicit `.0` components.
- `clamp` is defined for `project` only. `probe.*` and `glp.layer_biases` are
  defined for `project` only. A v5 file that combines them with `add`, `set`,
  or `basis` **MUST** be rejected. If any `probe.*` is present, the file
  **MUST** carry exactly one probe for every direction `(layer, component)`;
  partial probe coverage is fatal (the v4 parity rule).
- `set` and `basis` admit `stream_convention` absent or `mean` only. For
  `mean` on `S > 1` copies, the transform is computed on the mean over copies
  and the resulting delta is added to every copy. `single`, `per_stream`, and
  `concat` are invalid for `set` and `basis` in v5.
- `set` and `basis` at `hook_point = hc_fold_pre_engram` are invalid in v5:
  the companion writer has no defined meaning for a coordinate-set transform.
- `glp.gate != none` at `hook_point = hc_fold_pre_engram` is invalid in v5:
  a per-token gate has no defined companion-writer semantics at the fold.

## 2. Parameterized strength (`mode = set`)

`set` is the diagonal case of `basis` (`V = I`, `Q = direction.*`, all mix
`1`). It is kept as a mode because the common case is one direction per layer
with two scalar anchors.

### 2.1 Tensors

| Name | Shape | Meaning |
|---|---|---|
| `direction.<N>[.j]` | `width`, F32 | v4 directions; unit-norm; orthonormal for `rank > 1`. |
| `target.pos.<N>[.j]` | `1`, F32 | Positive anchor `a`: the projection `h·u` at `α = +1`. |
| `target.neg.<N>[.j]` | `1`, F32 | Negative anchor `b`: the projection at `α = -1`. |

The anchors are **scalars** (the measured projection endpoints), not width
vectors. `[.j]` follows the v4 rule: omit `.0`, write `.j` for `j >= 1`.

Both anchors **MUST** be present for every direction. A missing anchor is
fatal; there is no fallback to `add`.

### 2.2 Apply

With `alpha` in `[-1, 1]`:

```
t(alpha) = ((1 + alpha) / 2) * a + ((1 - alpha) / 2) * b
h        = h + sum_j (t_j(alpha_j) - h·u_j) * u_j
```

The sum is simultaneous: every `h·u_j` is read from the same input `h`. For
an orthonormal basis this equals sequential application; for a non-orthonormal
basis it does not, and the file is invalid. A reader **MUST** normalize an
accepted direction to unit length before applying it. For an accepted
near-orthonormal basis, use the Gram form: `G = UᵀU`, solve
`G c = t - Uᵀh`, and set `h = h + Uc`. This equals the sum for exact
orthonormal `U` and keeps the coordinate set idempotent within the v4
tolerance.

`set` is idempotent: applying it twice with the same alpha yields the same
hidden state (within F32 rounding).

### 2.3 Constraints

- `alpha` **MUST** be in `[-1, 1]`; values outside are a configuration error,
  not a silent clamp. A reader **MUST** reject them.
- `alpha_j` is the runtime per-attribute value when supplied, otherwise
  `glp.alpha_default` (default `1.0`). `glp.alpha_default` **MUST** be in
  `[-1, 1]`. `glp.dir_scales` and `glp.layer_scales` **MUST NOT** be used with
  `set`: they cannot express an arbitrary interval and are not part of the
  coordinate contract.
- `set` **MUST NOT** carry `clamp`, `probe.*`, `glp.layer_biases`,
  `glp.gate`, or a non-`mean` `stream_convention`.
- `glp.orthonormal = true` is required for `rank > 1`.

## 3. Correlated composition (`mode = basis`)

### 3.1 Tensors

| Name | Shape | Meaning |
|---|---|---|
| `basis.Q.<N>.<j>` | `width`, F32 | Column `j` of the orthonormal basis `Q` (`j = 0..k-1`). |
| `basis.V.<N>` | `k*k`, F32 | Optional row-major `k x k` matrix `V`; absent means `I_k`. |
| `basis.target.pos.<N>` | `k`, F32 | Positive anchors in attribute coordinates. |
| `basis.target.neg.<N>` | `k`, F32 | Negative anchors. |
| `basis.mix.<N>` | `k`, F32 | Optional per-attribute mix `m_j` in `[0, 1]`; absent means all `1`. |

`glp.rank` **MUST** equal `k`. `Q` **MUST** be orthonormal within the v4
tolerance (`1e-3` in float64 after reading the F32 tensors). `V` is row-major:
`V[i][j]` is the weight of attribute `j` in basis coordinate `i` (`q = V z`;
column `j` is attribute `j` expressed in `Q`). `V` **MUST** be invertible with
`cond_inf(V) <= 1e4`, where
`cond_inf(V) = ||V||_inf * ||V^{-1}||_inf`; a reader **MUST** reject a file
that violates the bound.

### 3.2 Apply

```
q_j   = h · Q_j
r     = h - sum_j q_j * Q_j
z     = V^{-1} q
z'_j  = (1 - m_j) * z_j + m_j * t_j(alpha_j)
h'    = r + sum_j (V z')_j * Q_j
```

`t_j` is the §2.2 anchor map. `m_j = 0` preserves attribute `j`; `m_j = 1`
sets it to the anchor target. `V = I` and all `m_j = 1` reduces to `set` with
`Q = direction.*`.

`basis` is idempotent when every `m_j = 1`. With `0 < m_j < 1` it is a
contraction toward the target and a second application changes the state.
With `m_j = 0` the attribute is preserved; an all-zero mix is the identity and
is idempotent.

### 3.3 Constraints

- The transform **MUST** be applied once, simultaneously. A reader **MUST NOT**
  apply attributes sequentially.
- `alpha_j` and `m_j` **MUST** be in `[-1, 1]` and `[0, 1]` respectively.
- `alpha_j` is the runtime per-attribute value when supplied, otherwise
  `glp.alpha_default` (default `1.0`). `glp.alpha_default` **MUST** be in
  `[-1, 1]`. `glp.dir_scales` and `glp.layer_scales` **MUST NOT** be used with
  `basis`.
- `basis` **MUST NOT** carry `clamp`, `probe.*`, `glp.layer_biases`,
  `glp.gate`, or a non-`mean` `stream_convention`.
- `glp.orthonormal = true` is required.
- `basis.*` with `mode != basis` is fatal; `mode = basis` without `Q` and both
  target vectors for every layer is fatal.

## 4. Memoryless gates

A gate scales the effective alpha from the current hidden state. v5 defines
two gates for `add` and `project` only. `set` and `basis` are unconditional;
their strength is `alpha`/`mix`.

### 4.1 Keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `glp.gate` | string | `none` | `none`, `linear`, or `posterior`. |
| `glp.gate.activation` | string | `identity` | `identity`, `sigmoid`, or `relu` (linear only). |
| `glp.gate.hard` | bool | `false` | Soft sigmoid or threshold at the decision boundary (posterior only). |

There is no `scope` (linear is per-token, posterior is per-dimension) and no
`phase` (gates apply in prefill and decode). `gate.*` tensors with
`glp.gate = none`, and `glp.gate.activation`/`glp.gate.hard` with
`glp.gate = none`, are fatal. `gate.w`/`gate.b` are linear-only;
`gate.mask`/`gate.mu_*`/`gate.sigma_*` are posterior-only; a mismatch is fatal.
An unknown gate or activation is fatal.

### 4.2 Linear gate

Tensors: `gate.w.<N>[.j]` (`width`, F32), `gate.b.<N>[.j]` (`1`, F32). The
width matches the direction under the file's `stream_convention`.

```
g       = w_g·h + b
g       = activation(g)
alpha_e = alpha * g
```

`w_g` is `gate.w`; it is distinct from the oblique-projection read probe `w`.

`alpha_e` scales the mode's operation. Under `clamp = relu`,
`glp.gate.activation` **MUST** be `sigmoid` or `relu`; `identity` is fatal
because a negative `g` would invert the half-space. The effective alpha is
non-negative; `g = 0` is a no-op.

### 4.3 Posterior gate (dimension)

Tensors per layer and direction: `gate.mask.<N>[.j]`,
`gate.mu_trigger.<N>[.j]`, `gate.mu_base.<N>[.j]`,
`gate.sigma_trigger.<N>[.j]`, `gate.sigma_base.<N>[.j]`, each `width`, F32.

`mu_trigger` is the class where the gate opens (the undesired/source
distribution); `mu_base` is the target/base class. This follows GAPS
([arXiv:2609.01878](https://arxiv.org/abs/2609.01878)), which fires when the
current activation is better explained by the source than the target. For
`S > 1`, the gate is evaluated in the file's `stream_convention` space: on the
mean vector for `mean`, on the full width for `per_stream`/`concat`.

```
lr_d = log N(h_d; mu_trigger_d, sigma_trigger_d)
     - log N(h_d; mu_base_d, sigma_base_d)
g_d  = sigmoid(lr_d)            if hard = false
g_d  = 1 if lr_d > 0 else 0     if hard = true
g_d  = 0                        if mask_d = 0
h_d  = h_d + alpha * g_d * u_d          (mode = add only)
```

`mask_d` **MUST** be `0` or `1`. `sigma_trigger_d` and `sigma_base_d` **MUST**
be finite and `> 0` for every dimension, including masked ones. For rank-k,
sum the per-direction terms at each dimension.

The posterior gate is defined for `mode = add` only. `project`, `set`, and
`basis` with a posterior gate **MUST** be rejected: a masked projection is not
a projection, and a coordinate set is not a per-dimension add.

### 4.4 Order and cache

1. Read `h·u` (or the v4 probe read `w·h - b` for `project`).
2. Apply `clamp` if present (`project` only).
3. Compute `g` and `alpha_e = alpha * g`.
4. Write the mode's update with `alpha_e`.

File gates are content gates, not authorization. A reader that implements the
v4 runtime gating **MUST** evaluate runtime eligibility first; a file gate
**MUST NOT** re-enable a token the runtime gate suppressed.

Gates are memoryless: `g` depends on `h` only, not on generated tokens. The
prefix-cache salt therefore **MUST** include the full semantic identity:
`glp.content_sha256`, `glp.mode`, `glp.hook_point`, `glp.alpha_default`,
`glp.dir_scales`, `glp.layer_scales`, `glp.layer_biases`, `glp.clamp`,
`glp.stream_convention`, `glp.gate`, `glp.gate.activation`, `glp.gate.hard`,
and `glp.enabled`. Any runtime `alpha`/`alpha_j` override and the tensor
name/layer map are part of the salt as well: `content_sha256` covers payload
bytes, not names or runtime strength. A file with `glp.enabled = false` may be
treated as unsteered.

## 5. Provenance

These keys are informational. Readers **MUST NOT** change apply behavior based
on them; inspect tooling **SHOULD** display them. They are exempt from the
`spec_version < 5` rejection rule.

| Key | Type | Meaning |
|---|---|---|
| `glp.centered` | bool | The shipped direction is already centered (producer-side). |
| `glp.contrast_kind` | string | `demonstration` or `instruction`. Producers **SHOULD** use demonstration pairs. |
| `glp.capture_sha256` | string | Hex SHA-256 over a canonical manifest of the capture corpus, tokenizer, layer span, and hook. |
| `glp.estimator` | string | `diffmean`, `leace`, `pca`, `lda`, `sae`, or `other:<name>`. |
| `glp.diagnostics` | string | Comma list of `L:omega=..,eta=..,beta=..,margin=..,norm=..`. |
| `glp.language_pair` | string | BCP-47 pair for language vectors, for example `en-fr`. |
| `glp.validation_json` | string | JSON object with suites and metrics. `glp.validation` remains the human-readable string. |

`glp.orientation_margin` **MUST** be measured on the read probe (`w`) for
oblique files, not on `d̂` (§6).

## 6. Corrections carried into v5

These close silent-wrong paths in v4. They apply to v5 files; v4 files keep
v4 behavior until a v4.1 revision.

1. **Sign under `relu`.** With `clamp = relu`, every effective alpha **MUST**
   be `>= 0`, `alpha_default` **MUST** be `>= 0`, and every `dir_scales` and
   `layer_scales` entry **MUST** be `>= 0`. A negative multiplier inverts the
   half-space; a zero multiplier is a no-op. A reader **MUST** reject the file
   otherwise. A linear gate under `relu` **MUST** use `sigmoid` or `relu`.
   Scale strings are parsed as finite decimals in every v5 file; malformed,
   non-finite, or colon-less `layer_scales` entries are fatal even when
   `clamp` is absent.
2. **Margin on the read probe.** Under oblique projection the half-space is
   decided by `w`, so `glp.orientation_margin` **MUST** be
   `E[w·h_pos] - E[w·h_neg]`, not `E[d̂·h_pos] - E[d̂·h_neg]`.
3. **Thresholds are not implicit.** `glp.clamp_tau` and `glp.layer_taus` are
   reserved. A v5 reader **MUST** reject them.
4. **Fold site convention.** At `hc_fold_pre_engram`, `glp.stream_convention`
   **MUST** be absent or `mean`. `single`, `per_stream`, and `concat` are
   undefined at a fold site and **MUST** be rejected.
5. **Hash order is numeric.** Tensor order is by integer `(layer, direction)`,
   never lexicographic: `direction.2` precedes `direction.10`.

## 7. Hashing

For `glp.spec_version = 5`, `glp.content_sha256` is the SHA-256 of the
concatenation of the present tensor payloads in this group order:

1. `direction.*`
2. `probe.*`
3. `target.*` (`set` mode)
4. `basis.*` (including `basis.target.*` and `basis.mix.*`)
5. `gate.*`

Within a group, sort by:

- `direction`, `probe`, `target`, `gate`: `(layer, j if present else 0, name)`,
  where `j` is the explicit `.j`; `name` is compared as ASCII bytes.
- `basis`: `(layer, j if present else -1, name)`. `basis.Q.<N>.<j>` has `j`;
  `basis.V.<N>`, `basis.target.*.<N>`, and `basis.mix.<N>` have no direction
  index and sort with `j = -1` (before `Q`).

Payloads are raw little-endian F32 bytes. Only present tensors are hashed. A
v5 file with no v5 tensors hashes exactly as it did under v4. A tensor name
that is not one of the forms in this section is fatal.

An orphan tensor is fatal: `target.*` without `set`, `basis.*` without
`basis`, `gate.*` without `glp.gate`, or `probe.*`/`glp.layer_biases` outside
`project`.

## 8. Conformance rules

| Rule | Requirement |
|---|---|
| v5-1 | `glp.spec_version = 5`, `glp.mode` present and one of `add`, `project`, `set`, `basis`. |
| v5-2 | Reject v5 semantic keys/tensors in files with `spec_version < 5`; §5 provenance keys are exempt. |
| v5-3 | `set`: scalar anchors per direction, unit/orthonormal directions, `alpha_j` in `[-1,1]` with `glp.alpha_default` in `[-1,1]` and no `dir_scales`/`layer_scales`, no clamp/probe/layer_biases/gate, `stream_convention` absent or `mean`, idempotent. |
| v5-4 | `basis`: `Q` orthonormal, `V` invertible with `cond_inf <= 1e4`, targets/mix shapes, `alpha_j` in `[-1,1]` with `glp.alpha_default` in `[-1,1]` and no `dir_scales`/`layer_scales`, `mix` in `[0,1]`, no clamp/probe/layer_biases/gate, `stream_convention` absent or `mean`, simultaneous transform. |
| v5-5 | Gates: `add`/`project` only; known type/activation; `mask` in `{0,1}`; `sigma > 0`; posterior only for `add`; relu requires `sigmoid`/`relu` and non-negative effective alpha; no `scope`/`phase`; no gate subkeys with `glp.gate = none`; no mixed gate tensor types. |
| v5-6 | `glp.enabled = false` is a bit-identical no-op; the file is still validated. |
| v5-7 | Layer 0 follows the v4 hook rule; v5 tensors at layer 0 outside `residual_stream_post_layer` are fatal. |
| v5-8 | Hash order and groups as in §7. |
| v5-9 | Prefix-cache salt includes every semantic key in §4.4. |
| v5-10 | Provenance keys never change apply behavior and are not version-gated. |
| v5-11 | File gates do not bypass v4 runtime gating. |
| v5-12 | v4 rule 10 applies to `add`/`project`; `set`/`basis` use `glp.enabled = false` for off. |
| v5-13 | `set`/`basis` and gates are invalid at `hc_fold_pre_engram`. |
| v5-14 | `center.*`, `logits_post_norm`, `glp.gate.phase`, `glp.gate.scope`, and `glp.gate = budget` are not v5; a v5 reader **MUST** reject them. |
| v5-15 | Names: omit `.0` on `direction`, `probe`, `target`, and `gate`; `basis.Q` requires an explicit `.j`; `basis.V`/`basis.mix`/`basis.target` carry no `.j`. |
| v5-16 | Orphan or malformed tensors are fatal: `probe.*` without `direction.*`, `target.*` without a matching direction, `gate.*` without a matching direction, `basis.V`/`basis.mix`/`basis.target` without `basis.Q` on the same layer. |
| v5-17 | v4 rule 15: `glp.layer_biases` is valid in `project` without `probe.*` (affine orthogonal projection); it is still project-only. |

## 9. Reference and validation

`tools/glp_v5_reference.py` implements the equations above in float64 and
`tests/test_glp_v5_reference.py` checks the algebraic claims:

- `set` reaches the target coordinate, is idempotent, and rejects
  non-orthonormal rank-k directions;
- `basis` is permutation-invariant, reconstructs exactly when coordinates are
  unchanged, leaves an attribute untouched at `mix = 0`, and rejects a
  non-orthonormal `Q`, a singular `V`, or an ill-conditioned `V`;
- linear and posterior gates change only the dimensions and coefficients they
  claim to; `mask = 0` and `g = 0` are no-ops; the posterior gate rejects
  non-`add` modes;
- hash ordering is numeric and handles absent direction indices.

Behavioral claims (delivery, KL, tool-call rates) are cited in §10 and are not
re-measured by these tests.

## 10. Evidence (non-normative)

| Source | What v5 takes |
|---|---|
| Centered Ablation, [arXiv:2611.20148](https://arxiv.org/abs/2611.20148) (2026-11) | Producer-side centering guidance; `omega`/`eta`/`beta` diagnostics. |
| Parameterized steering and steerable interval, [arXiv:2610.37517](https://arxiv.org/abs/2610.37517) (2026-10) | `mode = set`, scalar anchors, `alpha` in `[-1,1]`, idempotence; the orthogonal basis composition. |
| CLAS, [arXiv:2604.24693](https://arxiv.org/abs/2604.24693) (2026-04); contextual gates, [arXiv:2610.24906](https://arxiv.org/abs/2610.24906) (2026-10) | `gate = linear`, per-layer `w`/`b`. |
| GAPS, [arXiv:2609.01878](https://arxiv.org/abs/2609.01878) (2026-09) | `gate = posterior`, per-dimension mask and Gaussian likelihood ratio. |
| CLaS-Bench, [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1086/); Steering the Language Axis, [arXiv:2608.12334](https://arxiv.org/abs/2608.12334) (2026-08) | `language_pair`, per-layer span and scales, no universal layer. |
| Activation Steering Is a Data Problem, [arXiv:2612.08429](https://arxiv.org/abs/2612.08429) (2026-12) | `contrast_kind = demonstration`, `capture_sha256`. |
| Multi-category refusal, [arXiv:2602.02132](https://arxiv.org/abs/2602.02132) (2026-02); concept cones, [arXiv:2502.17420](https://arxiv.org/abs/2502.17420) (2025) | Rank-k probes remain the ablation primitive; per-category selection is not a v5 mode. |

## 11. Open questions

- **Logits site.** A last-layer logit bias is useful, but RMSNorm/LayerNorm
  require an exact re-evaluation or a radial Jacobian term. Deferred until the
  norm contract is specified and tested.
- **Budget / trajectory gates.** History-dependent; they change the cache salt
  and batch-independence contract.
- **Rotation.** ORBIT's norm-preserving rotation is a future `basis` flag.
- **SAE features and external providers.** Feature-level steering and learned
  fields need a model at inference; out of scope for a static container.
- **Per-head scope.** All v5 sites are residual-stream. Per-head edits need a
  site-addressing scheme and a capability check.
- **Centered rank-k.** Centering each of `k` orthonormal directions destroys
  orthonormality; only producer-side centering of a rank-1 direction is
  defined.
