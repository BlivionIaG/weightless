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


class CenteredAblation(Helpers):
    def test_preserves_common_mode_and_removes_orthogonal_component(self):
        mu = [2.0, 0.5, 0.0, 0.0]
        u = ref.unit([1.0, 0.4, 0.2, 0.1])
        h = [m + 2.0 * ui for m, ui in zip(mu, u)]

        uc = ref.centered_direction(u, mu)
        centered = ref.project_centered(h, u, mu)
        plain = ref.project(h, u)

        # both remove their own component
        self.assertAlmostEqual(ref.dot(centered, uc), 0.0, places=12)
        self.assertAlmostEqual(ref.dot(plain, u), 0.0, places=12)

        # the centered result stays parallel to the benign mean
        residual = ref.sub(centered, ref.scaled(
            mu, ref.dot(centered, mu) / ref.dot(mu, mu)))
        self.assertLess(ref.norm(residual), 1e-12)

        # the uncentered edit removes (mu.u)^2 of the common mode
        self.assertAlmostEqual(
            ref.dot(plain, mu),
            ref.dot(mu, mu) - ref.dot(mu, u) ** 2, places=12)
        self.assertGreater(ref.dot(centered, mu), ref.dot(plain, mu))

    def test_center_must_be_nonzero(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.centered_direction([1.0, 0.0], [0.0, 0.0])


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

    def test_center_is_applied_and_added_back(self):
        center = [0.1, -0.2, 0.3, 0.0]
        y = ref.basis_apply(self.x, self.Q, self.V, self.a, self.b,
                            self.alphas, center=center)
        y2 = ref.add(ref.basis_apply(ref.sub(self.x, center), self.Q, self.V,
                                     self.a, self.b, self.alphas), center)
        self.assertVecAlmostEqual(y, y2)

    def test_non_orthonormal_basis_is_rejected(self):
        bad = [self.Q[0], self.Q[0], self.Q[2]]
        with self.assertRaises(ref.GlpV5Error):
            ref.basis_apply(self.x, bad, self.V, self.a, self.b, self.alphas)

    def test_singular_v_is_rejected(self):
        bad = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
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

    def test_zero_alpha_is_a_no_op(self):
        h = [0.5, -1.0, 2.0, 0.0]
        self.assertEqual(ref.gated_add(h, [1.0, 1.0, 1.0, 1.0],
                                       0.0, [1.0, 1.0, 1.0, 1.0]), h)

    def test_posterior_gate_masks_dimensions(self):
        h = [0.5, -1.0, 2.0, 0.5]
        mask = [1.0, 0.0, 1.0, 1.0]
        mu_pos = [0.5, 0.0, 2.0, 1.0]
        mu_neg = [-0.5, 0.0, -2.0, -1.0]
        sigma = [1.0, 1.0, 1.0, 1.0]
        g = ref.gate_posterior(h, mask, mu_pos, mu_neg, sigma, sigma,
                               hard=True)
        self.assertEqual(g[1], 0.0)
        out = ref.gated_add(h, [1.0, 1.0, 1.0, 1.0], 1.0, g)
        self.assertEqual(out[1], h[1])
        for d in (0, 2, 3):
            self.assertNotEqual(out[d], h[d])


class LogitsSite(Helpers):
    def test_logits_site_equals_residual_edit(self):
        W_U = [[0.2, -0.4, 0.1, 0.3],
               [-0.5, 0.2, 0.0, 0.1],
               [0.3, 0.3, -0.2, 0.4],
               [0.1, -0.1, 0.5, -0.3],
               [-0.2, 0.4, 0.2, 0.0]]
        gain = [1.1, 0.9, 1.3, 0.7]
        h = [0.5, -0.7, 1.2, 0.3]
        u = ref.unit([1.0, -0.2, 0.4, 0.1])
        alpha = 0.6

        logits = [ref.dot(row, [g * hi for g, hi in zip(gain, h)])
                  for row in W_U]
        got = ref.apply_logits(logits, h, u, gain, W_U, alpha)

        h2 = ref.project(h, u, alpha)
        want = [ref.dot(row, [g * hi for g, hi in zip(gain, h2)])
                for row in W_U]
        self.assertVecAlmostEqual(got, want)


class Hashing(Helpers):
    def test_numeric_order_and_groups(self):
        names = ["direction.10", "direction.2", "probe.2", "center.3",
                 "target.pos.4.1", "basis.Q.4.0", "gate.w.4.0"]
        order = ref.canonical_order(names)
        self.assertLess(order.index("direction.2"),
                        order.index("direction.10"))
        groups = [name.split(".")[0] for name in order]
        self.assertEqual(groups, ["direction", "direction", "probe",
                                  "center", "target", "basis", "gate"])

    def test_hash_changes_with_a_value(self):
        one = ref.content_sha256({"direction.1": [1.0, 0.0]})
        two = ref.content_sha256({"direction.1": [1.0, 1e-6]})
        self.assertNotEqual(one, two)


class Conformance(Helpers):
    def test_v5_key_in_v4_is_rejected(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "4", "glp.gate": "linear"},
                         ["direction.1"])

    def test_set_requires_both_anchors(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set"},
                         ["direction.1", "target.pos.1"])

    def test_set_rejects_clamp(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "set",
                          "glp.clamp": "relu"},
                         ["direction.1", "target.pos.1", "target.neg.1"])

    def test_basis_requires_q(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                          "glp.rank": "2"},
                         ["basis.V.1", "basis.target.pos.1",
                          "basis.target.neg.1"])

    def test_budget_gate_is_reserved(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "budget"}, ["direction.1"])

    def test_posterior_requires_add(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.gate": "posterior"}, ["direction.1"])

    def test_linear_gate_requires_weights(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "linear"}, ["direction.1"])

    def test_linear_gate_valid(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.gate": "linear"},
                     ["direction.1", "gate.w.1", "gate.b.1"])

    def test_relu_rejects_identity_linear_gate(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.clamp": "relu", "glp.gate": "linear"},
                         ["direction.1", "gate.w.1", "gate.b.1"])

    def test_relu_accepts_sigmoid_linear_gate(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.clamp": "relu", "glp.gate": "linear",
                      "glp.gate.activation": "sigmoid"},
                     ["direction.1", "gate.w.1", "gate.b.1"])

    def test_posterior_requires_dimension_scope(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.gate": "posterior"},
                         ["direction.1", "gate.mask.1", "gate.mu_pos.1",
                          "gate.mu_neg.1", "gate.sigma_pos.1",
                          "gate.sigma_neg.1"])

    def test_posterior_valid(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                      "glp.gate": "posterior",
                      "glp.gate.scope": "dimension"},
                     ["direction.1", "gate.mask.1", "gate.mu_pos.1",
                      "gate.mu_neg.1", "gate.sigma_pos.1",
                      "gate.sigma_neg.1"])

    def test_relu_rejects_negative_scales(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.clamp": "relu", "glp.dir_scales": "-1"},
                         ["direction.1"])

    def test_thresholds_are_reserved(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.clamp_tau": "0.5"}, ["direction.1"])

    def test_fold_site_admits_only_mean(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "project",
                          "glp.hook_point": "hc_fold_pre_engram",
                          "glp.stream_convention": "per_stream"},
                         ["direction.1"])

    def test_logits_site_is_project_only(self):
        with self.assertRaises(ref.GlpV5Error):
            ref.validate({"glp.spec_version": "5", "glp.mode": "add",
                          "glp.hook_point": "logits_post_norm"},
                         ["direction.1"])

    def test_valid_set_and_basis(self):
        ref.validate({"glp.spec_version": "5", "glp.mode": "set"},
                     ["direction.1", "target.pos.1", "target.neg.1"])
        ref.validate({"glp.spec_version": "5", "glp.mode": "basis",
                      "glp.rank": "2"},
                     ["basis.Q.1.0", "basis.Q.1.1", "basis.V.1",
                      "basis.target.pos.1", "basis.target.neg.1"])


if __name__ == "__main__":
    unittest.main()
