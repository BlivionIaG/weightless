"""Property tests for the GLP v5 reference equations.

These validate the algebraic claims in docs/spec/GLP-v5.md. Behavioral
claims (delivery, KL, tool-call rates) are cited in the spec and are not
re-measured here.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import glp_v5_reference as ref  # noqa: E402


class Helpers(unittest.TestCase):
    def assertVecAlmostEqual(self, a, b, places=12):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=places)


class ParameterizedSteering(Helpers):
    def test_reaches_target_and_is_idempotent(self):
        h = [0.3, -1.2, 0.7, 2.0]
        u = ref.unit([1.0, 0.2, -0.5, 0.1])
        a, b = 1.5, -0.5

        for alpha in (-1.0, -0.3, 0.0, 0.7, 1.0):
            t = ((1.0 + alpha) / 2.0) * a + ((1.0 - alpha) / 2.0) * b
            h1 = ref.set_coordinate(h, u, a, b, alpha)
            self.assertAlmostEqual(ref.dot(h1, u), t, places=12)
            h2 = ref.set_coordinate(h1, u, a, b, alpha)
            self.assertVecAlmostEqual(h1, h2)

    def test_rank_k_sets_each_coordinate(self):
        us = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        a, b = [1.0, 2.0], [-1.0, -2.0]
        alphas = [0.5, -0.5]
        h = [0.2, 0.3, 0.4, 0.5]
        out = ref.set_rank(h, us, a, b, alphas)
        for j in range(2):
            t = ((1.0 + alphas[j]) / 2.0) * a[j] + \
                ((1.0 - alphas[j]) / 2.0) * b[j]
            self.assertAlmostEqual(ref.dot(out, us[j]), t, places=12)

    def test_rank_k_rejects_non_orthonormal_directions(self):
        us = [[1.0, 0.0], [1.0, 0.0]]
        with self.assertRaises(ref.GlpV5Error):
            ref.set_rank([0.0, 0.0], us, [1.0, 1.0], [-1.0, -1.0],
                         [0.0, 0.0])

    def test_alpha_outside_range_is_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.set_coordinate([0.0, 0.0], [1.0, 0.0], 1.0, -1.0, 1.5)


class BasisComposition(Helpers):
    def setUp(self):
        self.Q = [[1.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0]]
        self.V = [[1.0, 0.2, 0.0],
                  [0.0, 1.0, 0.3],
                  [0.1, 0.0, 1.0]]
        self.a = [1.0, 2.0, 3.0]
        self.b = [-1.0, -2.0, -3.0]
        self.alphas = [0.5, -0.25, 1.0]
        self.x = [0.4, -1.1, 2.3, 0.7]

    def test_permutation_invariance(self):
        y = ref.basis_apply(self.x, self.Q, self.V,
                            self.a, self.b, self.alphas)
        perm = [2, 0, 1]
        Qp = [self.Q[i] for i in perm]
        Vp = [[self.V[perm[i]][perm[j]] for j in range(3)] for i in range(3)]
        yp = ref.basis_apply(self.x, Qp, Vp,
                             [self.a[i] for i in perm],
                             [self.b[i] for i in perm],
                             [self.alphas[i] for i in perm])
        self.assertVecAlmostEqual(y, yp)

    def test_reconstruction_when_coordinates_are_unchanged(self):
        q = [ref.dot(self.x, col) for col in self.Q]
        z = ref.solve(self.V, q)
        alphas = [2.0 * (zj - bj) / (aj - bj) - 1.0
                  for zj, aj, bj in zip(z, self.a, self.b)]
        y = ref.basis_apply(self.x, self.Q, self.V,
                            self.a, self.b, alphas)
        self.assertVecAlmostEqual(y, self.x)

    def test_mix_zero_is_a_no_op(self):
        y = ref.basis_apply(self.x, self.Q, self.V, self.a, self.b,
                            self.alphas, mix=[0.0, 0.0, 0.0])
        self.assertVecAlmostEqual(y, self.x)

    def test_mix_one_is_idempotent(self):
        y = ref.basis_apply(self.x, self.Q, self.V, self.a, self.b,
                            self.alphas, mix=[1.0, 1.0, 1.0])
        y2 = ref.basis_apply(y, self.Q, self.V, self.a, self.b,
                             self.alphas, mix=[1.0, 1.0, 1.0])
        self.assertVecAlmostEqual(y, y2)

    def test_default_v_is_identity(self):
        y = ref.basis_apply(self.x, self.Q, None, self.a, self.b,
                            self.alphas)
        ident = [[1.0 if i == j else 0.0 for j in range(3)]
                 for i in range(3)]
        y2 = ref.basis_apply(self.x, self.Q, ident, self.a, self.b,
                             self.alphas)
        self.assertVecAlmostEqual(y, y2)

    def test_non_orthonormal_basis_is_rejected(self):
        bad = [self.Q[0], self.Q[0], self.Q[2]]
        with self.assertRaises(ref.GlpV5Error):
            ref.basis_apply(self.x, bad, self.V, self.a, self.b, self.alphas)

    def test_singular_v_is_rejected(self):
        bad = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        with self.assertRaises(ref.GlpV5Error):
            ref.basis_apply(self.x, self.Q, bad, self.a, self.b, self.alphas)

    def test_ill_conditioned_v_is_rejected(self):
        bad = [[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-6, 0.0], [0.0, 0.0, 1.0]]
        with self.assertRaises(ref.GlpV5Error):
            ref.basis_apply(self.x, self.Q, bad, self.a, self.b, self.alphas)


class Gates(Helpers):
    def test_linear_gate(self):
        h = [0.5, -1.0, 2.0, 0.0]
        w = [0.2, -0.3, 0.1, 0.4]
        b = 0.1
        g = ref.gate_linear(h, w, b)
        self.assertAlmostEqual(g, ref.dot(h, w) + b)
        self.assertTrue(0.0 < ref.gate_linear(h, w, b, "sigmoid") < 1.0)
        self.assertEqual(ref.gate_linear(h, w, b, "relu"), max(0.0, g))

    def test_sigmoid_does_not_overflow(self):
        g = ref.gate_linear([1.0], [-1.0], -1000.0, "sigmoid")
        self.assertGreaterEqual(g, 0.0)
        self.assertLess(g, 1e-300)

    def test_zero_alpha_is_a_no_op(self):
        h = [0.5, -1.0, 2.0, 0.0]
        self.assertEqual(ref.gated_add(h, [1.0, 1.0, 1.0, 1.0],
                                       0.0, [1.0, 1.0, 1.0, 1.0]), h)

    def test_posterior_gate_trigger_and_mask(self):
        h = [0.5, -1.0, 2.0, 0.5]
        mask = [1.0, 0.0, 1.0, 1.0]
        mu_trigger = [0.5, 0.0, 2.0, 1.0]
        mu_base = [-0.5, 0.0, -2.0, -1.0]
        sigma = [1.0, 1.0, 1.0, 1.0]
        g = ref.gate_posterior(h, mask, mu_trigger, mu_base, sigma, sigma,
                               hard=True)
        self.assertEqual(g[1], 0.0)
        out = ref.gated_add(h, [1.0, 1.0, 1.0, 1.0], 1.0, g)
        self.assertEqual(out[1], h[1])
        for d in (0, 2, 3):
            self.assertNotEqual(out[d], h[d])

    def test_posterior_rejects_non_binary_mask_and_zero_sigma(self):
        h = [0.5]
        with self.assertRaises(ref.GlpV5Error):
            ref.gate_posterior(h, [0.5], [0.0], [0.0], [1.0], [1.0])
        with self.assertRaises(ref.GlpV5Error):
            ref.gate_posterior(h, [1.0], [0.0], [0.0], [0.0], [1.0])


class Hashing(Helpers):
    def test_numeric_order_and_groups(self):
        names = ["direction.10", "direction.2", "probe.2", "target.pos.4.1",
                 "basis.Q.4.0", "gate.w.4.0"]
        order = ref.canonical_order(names)
        self.assertLess(order.index("direction.2"),
                        order.index("direction.10"))
        groups = [name.split(".")[0] for name in order]
        self.assertEqual(groups, ["direction", "direction", "probe",
                                  "target", "basis", "gate"])

    def test_basis_absent_index_sorts_before_q(self):
        order = ref.canonical_order(["basis.Q.4.0", "basis.V.4",
                                     "basis.target.pos.4"])
        self.assertEqual(order[0], "basis.V.4")
        self.assertEqual(order[1], "basis.target.pos.4")
        self.assertEqual(order[2], "basis.Q.4.0")

    def test_hash_changes_with_a_value(self):
        one = ref.content_sha256({"direction.1": [1.0, 0.0]})
        two = ref.content_sha256({"direction.1": [1.0, 1e-6]})
        self.assertNotEqual(one, two)


class Conformance(Helpers):
    def test_v5_key_in_v4_is_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "4", "glp.mode": "project",
                          "glp.gate": "linear"}, ["direction.1"])

    def test_v4_informational_key_is_allowed(self):
        ref.validate({"glp.spec_version": "4", "glp.mode": "project",
                      "glp.contrast_kind": "demonstration"}, ["direction.1"])

    def test_mode_and_version_are_required(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5"}, ["direction.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.mode": "add"}, ["direction.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "0", "glp.mode": "add"},
                         ["direction.1"])

    def test_set_requires_both_anchors(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set"},
                         ["direction.1", "target.pos.1"])

    def test_set_rejects_clamp_probe_gate_and_non_mean(self):
        for meta, tensors in (
                ({"glp.clamp": "relu"}, ["direction.1", "target.pos.1",
                                         "target.neg.1"]),
                ({"glp.gate": "linear"}, ["direction.1", "target.pos.1",
                                          "target.neg.1"]),
                ({"glp.stream_convention": "per_stream"},
                 ["direction.1", "target.pos.1", "target.neg.1"])):
            with self.assertRaises(ref.GlpV5Error):
                ref.validate(dict({"glp.spec_version": "5",
                                   "glp.mode": "set"}, **meta), tensors)

    def test_set_rank_two_requires_orthonormal(self):
        meta = {"glp.spec_version": "5", "glp.mode": "set", "glp.rank": "2"}
        tensors = ["direction.1", "direction.1.1", "target.pos.1",
                   "target.neg.1", "target.pos.1.1", "target.neg.1.1"]
        with self.assertRaises(ref.GlpV5Error):
            ref.validate(meta, tensors)
        meta["glp.orthonormal"] = "true"
        ref.validate(meta, tensors)

    def test_set_at_fold_site_is_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set",
                          "glp.hook_point": "hc_fold_pre_engram"},
                         ["direction.1", "target.pos.1", "target.neg.1"])

    def test_basis_requires_q_and_orthonormal(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "2", "glp.orthonormal": "true"},
                         ["basis.V.1", "basis.target.pos.1",
                          "basis.target.neg.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "2"},
                         ["basis.Q.1.0", "basis.Q.1.1",
                          "basis.target.pos.1", "basis.target.neg.1"])

    def test_basis_valid_and_rejects_direction(self):
        meta = {"glp.spec_version": "5", "glp.mode": "basis",
                "glp.rank": "2", "glp.orthonormal": "true"}
        tensors = ["basis.Q.1.0", "basis.Q.1.1", "basis.target.pos.1",
                   "basis.target.neg.1"]
        ref.validate(meta, tensors)
        with self.assertRaises(ref.GlpV5Error):
            ref.validate(meta, tensors + ["direction.1"])

    def test_linear_gate_requires_weights(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "linear"}, ["direction.1"])

    def test_linear_gate_valid(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.gate": "linear"},
                     ["direction.1", "gate.w.1", "gate.b.1"])

    def test_gate_on_set_or_basis_is_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set",
                          "glp.gate": "linear"},
                         ["direction.1", "target.pos.1", "target.neg.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "1", "glp.orthonormal": "true",
                          "glp.gate": "linear"},
                         ["basis.Q.1.0", "basis.target.pos.1",
                          "basis.target.neg.1"])

    def test_posterior_requires_add_and_tensors(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.gate": "posterior"}, ["direction.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "posterior"}, ["direction.1"])

    def test_posterior_valid(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.gate": "posterior"},
                     ["direction.1", "gate.mask.1", "gate.mu_trigger.1",
                      "gate.mu_base.1", "gate.sigma_trigger.1",
                      "gate.sigma_base.1"])

    def test_relu_requires_non_negative_activation(self):
        meta = {"glp.spec_version": "5", "glp.mode": "project",
                "glp.clamp": "relu", "glp.gate": "linear"}
        tensors = ["direction.1", "gate.w.1", "gate.b.1"]
        with self.assertRaises(ref.GlpV5Error):
            ref.validate(meta, tensors)
        meta["glp.gate.activation"] = "sigmoid"
        ref.validate(meta, tensors)

    def test_relu_rejects_negative_scales_and_alpha(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.clamp": "relu", "glp.dir_scales": "-1"},
                         ["direction.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.clamp": "relu", "glp.alpha_default": "-1"},
                         ["direction.1"])

    def test_fold_site_admits_only_mean(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.hook_point": "hc_fold_pre_engram",
                          "glp.stream_convention": "per_stream"},
                         ["direction.1"])

    def test_reserved_and_not_in_v5_keys_are_rejected(self):
        for meta in ({"glp.clamp_tau": "0.5"},
                     {"glp.gate.phase": "decode"},
                     {"glp.gate.scope": "token"},
                     {"glp.gate": "budget"}):
            with self.assertRaises(ref.GlpV5Error):
                ref.validate(dict({"glp.spec_version": "5",
                                   "glp.mode": "project"}, **meta),
                             ["direction.1"])

    def test_center_and_logits_are_not_v5(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project"},
                         ["direction.1", "center.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.hook_point": "logits_post_norm"},
                         ["direction.1"])

    def test_layer_zero_requires_residual_hook(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add"},
                         ["direction.0"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.hook_point": "residual_stream_post_layer"},
                     ["direction.0"])

    def test_probe_and_biases_are_project_only(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add"},
                         ["direction.1", "probe.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.layer_biases": "1:0.1"}, ["direction.1"])
        # v4 rule 15: a bias without probe.* is valid in project mode.
        ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                      "glp.layer_biases": "1:0.1"}, ["direction.1"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                      "glp.layer_biases": "1:0.1"},
                     ["direction.1", "probe.1"])

    def test_enabled_is_validated(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.enabled": "false"}, ["direction.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.enabled": "maybe"}, ["direction.1"])


class Hardening(unittest.TestCase):
    def test_set_coordinate_requires_unit_direction(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.set_coordinate([1.0, 0.0], [2.0, 0.0], 1.0, -1.0, 0.0)
        with self.assertRaises(ref.GlpV5Error):
            ref.set_coordinate([1.0, 0.0], [float("nan"), 0.0],
                               1.0, -1.0, 0.0)

    def test_nan_is_rejected_in_orthonormal_and_solve(self):
        self.assertFalse(ref.is_orthonormal([[float("nan"), 0.0]]))
        with self.assertRaises(ref.GlpV5Error):
            ref.solve([[float("nan")]], [1.0])
        with self.assertRaises(ref.GlpV5Error):
            ref.condition_inf([[float("nan")]])

    def test_posterior_rejects_nonfinite_sigma(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.gate_posterior([0.0], [1.0], [0.0], [0.0],
                               [float("inf")], [1.0])

    def test_unknown_clamp_and_stream(self):
        for meta in ({"glp.clamp": "tanh"},
                     {"glp.stream_convention": "weird"}):
            with self.assertRaises(ref.GlpV5Error):
                ref.validate(dict({"glp.spec_version": "5",
                                   "glp.mode": "project"}, **meta),
                             ["direction.1"])

    def test_gate_subkeys_without_gate(self):
        for key in ("glp.gate.activation", "glp.gate.hard"):
            with self.assertRaises(ref.GlpV5Error):
                ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                              key: "x"}, ["direction.1"])

    def test_rank_and_orthonormal_apply_to_add(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.rank": "2"},
                         ["direction.1", "direction.1.1"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.rank": "2", "glp.orthonormal": "true"},
                     ["direction.1", "direction.1.1"])

    def test_set_and_basis_reject_scales_and_bad_alpha_default(self):
        set_tensors = ["direction.1", "target.pos.1", "target.neg.1"]
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set",
                          "glp.dir_scales": "1"}, set_tensors)
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set",
                          "glp.alpha_default": "1.5"}, set_tensors)
        basis_tensors = ["basis.Q.1.0", "basis.target.pos.1",
                         "basis.target.neg.1"]
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "1", "glp.orthonormal": "true",
                          "glp.layer_scales": "1:0.5"}, basis_tensors)
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "1", "glp.orthonormal": "true",
                          "glp.alpha_default": "-1.5"}, basis_tensors)

    def test_basis_q_requires_j_and_v_has_no_j(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "1", "glp.orthonormal": "true"},
                         ["basis.Q.1", "basis.target.pos.1",
                          "basis.target.neg.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "1", "glp.orthonormal": "true"},
                         ["basis.Q.1.0", "basis.V.1.0",
                          "basis.target.pos.1", "basis.target.neg.1"])

    def test_explicit_zero_component_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add"},
                         ["direction.1.0"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.gate": "linear"},
                         ["direction.1", "probe.1.0",
                          "gate.w.1", "gate.b.1"])

    def test_probe_without_direction_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project"},
                         ["probe.1"])

    def test_gate_type_mismatch_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "linear"},
                         ["direction.1", "gate.mask.1",
                          "gate.w.1", "gate.b.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "posterior"},
                         ["direction.1", "gate.w.1", "gate.b.1",
                          "gate.mask.1", "gate.mu_trigger.1",
                          "gate.mu_base.1", "gate.sigma_trigger.1",
                          "gate.sigma_base.1"])

    def test_layer_scales_requires_colon(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.clamp": "relu",
                          "glp.layer_scales": "1"}, ["direction.1"])

    def test_spec_version_and_rank_are_wrapped(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "x", "glp.mode": "add"},
                         ["direction.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.rank": "x"}, ["direction.1"])

    def test_v4_allows_absent_mode_and_clamp_tau(self):
        ref.validate({"glp.spec_version": "4",
                      "glp.clamp_tau": "0.5"}, ["direction.1"])

    def test_gate_at_fold_site_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "linear",
                          "glp.hook_point": "hc_fold_pre_engram"},
                         ["direction.1", "gate.w.1", "gate.b.1"])


class ThirdReviewGaps(unittest.TestCase):
    def test_layer_zero_target_and_gate_names_are_valid(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "set",
                      "glp.hook_point": "residual_stream_post_layer"},
                     ["direction.0", "target.pos.0", "target.neg.0"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.hook_point": "residual_stream_post_layer",
                      "glp.gate": "linear"},
                     ["direction.0", "gate.w.0", "gate.b.0"])

    def test_direction_component_rank(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add"},
                         ["direction.1", "direction.1.1"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.rank": "2", "glp.orthonormal": "true"},
                     ["direction.1", "direction.1.1"])
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.rank": "2", "glp.orthonormal": "true"},
                         ["direction.1"])

    def test_masked_posterior_still_checks_sigma(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.gate_posterior([0.0], [0.0], [0.0], [0.0],
                               [float("inf")], [1.0])

    def test_set_rejects_nonfinite_h(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.set_coordinate([float("inf"), 0.0], [1.0, 0.0],
                               1.0, -1.0, 0.0)
        with self.assertRaises(ref.GlpV5Error):
            ref.set_rank([float("inf"), 0.0],
                         [[1.0, 0.0], [0.0, 1.0]],
                         [1.0, 1.0], [-1.0, -1.0], [0.0, 0.0])

    def test_malformed_names_rejected(self):
        for name in ("direction.foo", "target.foo.1",
                     "gate.foo.1", "basis.foo.1"):
            with self.assertRaises(ref.GlpV5Error):
                ref.validate({"glp.spec_version": "5", "glp.mode": "add"},
                             [name])

    def test_scales_syntax_without_relu(self):
        for meta in ({"glp.dir_scales": "nan"},
                     {"glp.layer_scales": "1"},
                     {"glp.layer_scales": "1:inf"}):
            with self.assertRaises(ref.GlpV5Error):
                ref.validate(dict({"glp.spec_version": "5",
                                   "glp.mode": "project"}, **meta),
                             ["direction.1"])


class CodexFindings(unittest.TestCase):
    def assertVecAlmostEqual(self, x, y, places=12):
        self.assertEqual(len(x), len(y))
        for a, b in zip(x, y):
            self.assertAlmostEqual(a, b, places=places)

    def test_set_normalizes_accepted_direction(self):
        u = [1.0004, 0.0, 0.0]
        h = [0.3, -0.7, 1.1]
        a, b, alpha = 1.0, -1.0, 0.3
        t = ((1.0 + alpha) / 2.0) * a + ((1.0 - alpha) / 2.0) * b
        h1 = ref.set_coordinate(h, u, a, b, alpha)
        self.assertAlmostEqual(ref.dot(h1, ref.unit(u)), t, places=12)
        h2 = ref.set_coordinate(h1, u, a, b, alpha)
        self.assertVecAlmostEqual(h1, h2)

    def test_set_rank_normalizes_accepted_directions(self):
        us = [[1.0004, 0.0, 0.0], [0.0, 1.0, 0.0]]
        h = [0.3, -0.7, 1.1]
        out = ref.set_rank(h, us, [1.0, 2.0], [-1.0, -2.0], [0.3, -0.4])
        out2 = ref.set_rank(out, us, [1.0, 2.0], [-1.0, -2.0], [0.3, -0.4])
        self.assertVecAlmostEqual(out, out2)

    def test_basis_accepts_scaled_v(self):
        Q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        V = [[1e-20, 0.0], [0.0, 1e-20]]
        h = [0.5, -0.7, 0.2]
        # A scaled identity has cond_inf = 1 and must not be rejected as
        # singular. mix=0 is the identity for any invertible V.
        y = ref.basis_apply(h, Q, V, [1.0, 2.0], [-1.0, -2.0],
                            [0.3, -0.4], mix=[0.0, 0.0])
        self.assertVecAlmostEqual(y, h)

    def test_probe_coverage_must_match_directions(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project"},
                         ["direction.1", "direction.2", "probe.1"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "project"},
                     ["direction.1", "direction.2", "probe.1", "probe.2"])

    def test_probe_coverage_must_match_components(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.rank": "2", "glp.orthonormal": "true"},
                         ["direction.1", "direction.1.1", "probe.1"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                      "glp.rank": "2", "glp.orthonormal": "true"},
                     ["direction.1", "direction.1.1",
                      "probe.1", "probe.1.1"])


if __name__ == "__main__":
    unittest.main()
