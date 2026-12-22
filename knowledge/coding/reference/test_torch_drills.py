"""Assertions for reference/torch_drills.py (drills 01-12).

REQUIRES PyTorch. This suite was NOT executed in the environment where the
pack was prepared (no torch installed); it was syntax-checked only. In a
PyTorch environment run:

    python reference/test_torch_drills.py -v
"""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from torch_drills import (
    CausalSelfAttentionWithCache,
    CrossAttention,
    GroupedQuerySelfAttention,
    MLPResidualBlock,
    MultiHeadSelfAttention,
    attention_core,
    causal_allowed_mask,
    cross_entropy_from_logits,
    dpo_loss,
    expand_kv_heads,
    grouped_query_attention,
    grpo_loss,
    kl_p_to_q,
    layer_norm,
    masked_softmax,
    ppo_clipped_policy_loss,
    self_attention_allowed_mask,
    sequence_logprob,
    stable_softmax,
)


class SoftmaxTests(unittest.TestCase):
    def test_matches_torch(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 4) * 5
        out = stable_softmax(x)
        self.assertEqual(tuple(out.shape), tuple(x.shape))
        torch.testing.assert_close(out, torch.softmax(x, dim=-1))
        torch.testing.assert_close(out.sum(dim=-1), torch.ones(2, 3))

    def test_large_logits_are_finite(self):
        x = torch.tensor([[1000.0, 1001.0, 999.0], [-2.0, 0.0, 2.0]])
        out = stable_softmax(x)
        self.assertTrue(bool(torch.isfinite(out).all()))
        torch.testing.assert_close(out.sum(dim=-1), torch.ones(2))

    def test_masked_softmax(self):
        scores = torch.tensor([[2.0, 1.0, 3.0], [1.0, 1.0, 1.0]])
        allowed = torch.tensor([[True, False, True], [False, False, False]])
        out = masked_softmax(scores, allowed)
        self.assertEqual(tuple(out.shape), (2, 3))
        pair = torch.softmax(torch.tensor([2.0, 3.0]), dim=-1)
        torch.testing.assert_close(
            out[0], torch.tensor([float(pair[0]), 0.0, float(pair[1])])
        )
        torch.testing.assert_close(out[1], torch.zeros(3))

        broadcast = masked_softmax(scores, torch.tensor([True, False, True]))
        torch.testing.assert_close(broadcast[0], out[0])
        torch.testing.assert_close(broadcast[1], torch.tensor([0.5, 0.0, 0.5]))

    def test_gradient_matches_torch_softmax(self):
        torch.manual_seed(1)
        x = torch.randn(2, 3, requires_grad=True)
        weights = torch.randn(2, 3)
        (stable_softmax(x) * weights).sum().backward()
        grad = x.grad.detach().clone()
        x2 = x.detach().clone().requires_grad_(True)
        (torch.softmax(x2, dim=-1) * weights).sum().backward()
        torch.testing.assert_close(grad, x2.grad)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            stable_softmax(torch.ones(2, 0))
        with self.assertRaises(ValueError):
            stable_softmax(torch.tensor(1.0))
        with self.assertRaises(TypeError):
            stable_softmax(torch.tensor([1, 2]))
        with self.assertRaises(TypeError):
            masked_softmax(torch.ones(2, 3), torch.ones(2, 3))
        with self.assertRaises(ValueError):
            masked_softmax(torch.ones(2, 3), torch.ones(2, 2, dtype=torch.bool))


class CrossEntropyTests(unittest.TestCase):
    def test_matches_torch_cross_entropy_and_grad(self):
        torch.manual_seed(0)
        logits = torch.randn(4, 5, requires_grad=True)
        targets = torch.tensor([0, 3, 1, 4])
        ours = cross_entropy_from_logits(logits, targets)
        reference = F.cross_entropy(logits, targets)
        torch.testing.assert_close(ours, reference)
        ours.backward()
        grad = logits.grad.detach().clone()
        logits2 = logits.detach().clone().requires_grad_(True)
        F.cross_entropy(logits2, targets).backward()
        torch.testing.assert_close(grad, logits2.grad)

    def test_reductions(self):
        torch.manual_seed(1)
        logits = torch.randn(3, 4)
        targets = torch.tensor([2, 0, 3])
        per_row = cross_entropy_from_logits(logits, targets, reduction="none")
        self.assertEqual(tuple(per_row.shape), (3,))
        torch.testing.assert_close(per_row, F.cross_entropy(logits, targets, reduction="none"))
        torch.testing.assert_close(
            cross_entropy_from_logits(logits, targets, reduction="sum"), per_row.sum()
        )
        torch.testing.assert_close(
            cross_entropy_from_logits(logits, targets, reduction="mean"), per_row.mean()
        )

    def test_ignore_index_matches_valid_subset(self):
        torch.manual_seed(2)
        logits = torch.randn(4, 5, requires_grad=True)
        targets = torch.tensor([0, -100, 1, -100])
        ours = cross_entropy_from_logits(logits, targets, ignore_index=-100)
        expected = F.cross_entropy(logits.detach()[[0, 2]], targets[[0, 2]])
        torch.testing.assert_close(ours, expected)
        ours.backward()
        self.assertTrue(bool((logits.grad[[1, 3]] == 0).all()))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_all_ignored_is_zero(self):
        torch.manual_seed(3)
        logits = torch.randn(3, 4)
        targets = torch.full((3,), -100, dtype=torch.long)
        self.assertEqual(
            cross_entropy_from_logits(logits, targets, ignore_index=-100).item(), 0.0
        )
        self.assertEqual(
            cross_entropy_from_logits(
                logits, targets, ignore_index=-100, reduction="sum"
            ).item(),
            0.0,
        )
        none = cross_entropy_from_logits(
            logits, targets, ignore_index=-100, reduction="none"
        )
        torch.testing.assert_close(none, torch.zeros(3))

    def test_shift_invariance_and_stability(self):
        torch.manual_seed(4)
        logits = torch.randn(3, 4)
        targets = torch.tensor([0, 1, 2])
        base = cross_entropy_from_logits(logits, targets)
        shifted = cross_entropy_from_logits(logits + 100.0, targets)
        self.assertTrue(bool(torch.isfinite(shifted)))
        torch.testing.assert_close(base, shifted, rtol=1e-4, atol=1e-4)

    def test_invalid_inputs(self):
        logits = torch.randn(2, 3)
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(logits, torch.tensor([0]))
        with self.assertRaises(TypeError):
            cross_entropy_from_logits(logits, torch.tensor([0.0, 1.0]))
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(logits, torch.tensor([0, 3]))
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(logits, torch.tensor([0, -1]))
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(logits, torch.tensor([0, 1]), reduction="bad")
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(torch.randn(2, 0), torch.tensor([0, 0]))


class KLLossTests(unittest.TestCase):
    def test_matches_manual_formula_and_reductions(self):
        torch.manual_seed(0)
        p = torch.randn(2, 3, 5)
        q = torch.randn(2, 3, 5)
        valid = torch.tensor([[True, True, False], [True, False, True]])
        log_p = torch.log_softmax(p, dim=-1)
        log_q = torch.log_softmax(q, dim=-1)
        items = (log_p.exp() * (log_p - log_q)).sum(dim=-1)

        ours = kl_p_to_q(p, q, valid=valid)
        expected = items.masked_fill(~valid, 0.0).sum() / valid.sum()
        torch.testing.assert_close(ours, expected)

        none = kl_p_to_q(p, q, valid=valid, reduction="none")
        self.assertEqual(tuple(none.shape), (2, 3))
        torch.testing.assert_close(none, items.masked_fill(~valid, 0.0))
        torch.testing.assert_close(
            kl_p_to_q(p, q, valid=valid, reduction="sum"),
            items.masked_fill(~valid, 0.0).sum(),
        )
        self.assertLess(abs(kl_p_to_q(p, p).item()), 1e-6)
        self.assertGreaterEqual(kl_p_to_q(p, q).item(), -1e-6)

    def test_all_invalid_and_direction(self):
        torch.manual_seed(1)
        p = torch.randn(2, 3, 5)
        q = torch.randn(2, 3, 5)
        all_bad = torch.zeros(2, 3, dtype=torch.bool)
        self.assertEqual(kl_p_to_q(p, q, valid=all_bad).item(), 0.0)

        # Asymmetric 3-class example: with only 2 classes, swapping p and q gives
        # the same KL value, so a non-symmetric example is required here.
        p_logits = torch.log(torch.tensor([[0.7, 0.2, 0.1]]))
        q_logits = torch.log(torch.tensor([[0.2, 0.3, 0.5]]))
        forward = kl_p_to_q(p_logits, q_logits).item()
        reverse = kl_p_to_q(q_logits, p_logits).item()
        self.assertGreater(forward, 0.1)
        self.assertGreater(reverse, 0.1)
        self.assertNotAlmostEqual(forward, reverse, places=4)

    def test_gradient_formulas(self):
        torch.manual_seed(3)
        p_logits = torch.randn(2, 3, 4, requires_grad=True)
        q_logits = torch.randn(2, 3, 4, requires_grad=True)
        valid = torch.tensor([[True, True, False], [True, False, True]])
        loss = kl_p_to_q(p_logits, q_logits, valid=valid)
        loss.backward()

        log_p = torch.log_softmax(p_logits.detach(), dim=-1)
        log_q = torch.log_softmax(q_logits.detach(), dim=-1)
        p_prob = log_p.exp()
        q_prob = log_q.exp()
        kl_items = (p_prob * (log_p - log_q)).sum(dim=-1, keepdim=True)
        mask = valid.unsqueeze(-1).to(loss.dtype)
        count = valid.sum().to(loss.dtype)
        expected_q = (q_prob - p_prob) * mask / count
        expected_p = p_prob * ((log_p - log_q) - kl_items) * mask / count
        torch.testing.assert_close(q_logits.grad, expected_q, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p_logits.grad, expected_p, rtol=1e-5, atol=1e-5)

    def test_invalid_inputs(self):
        p = torch.randn(2, 3, 4)
        q = torch.randn(2, 3, 4)
        with self.assertRaises(ValueError):
            kl_p_to_q(p, torch.randn(2, 3, 5))
        with self.assertRaises(ValueError):
            kl_p_to_q(p[0, 0], q[0, 0])
        with self.assertRaises(ValueError):
            kl_p_to_q(p, q, valid=torch.ones(2, 2, dtype=torch.bool))
        with self.assertRaises(TypeError):
            kl_p_to_q(p, q, valid=torch.ones(2, 3))
        with self.assertRaises(ValueError):
            kl_p_to_q(p, q, reduction="bad")


class AttentionCoreTests(unittest.TestCase):
    def test_shapes_and_manual_reference(self):
        torch.manual_seed(0)
        q = torch.randn(2, 3, 4, 5)
        k = torch.randn(2, 3, 7, 5)
        v = torch.randn(2, 3, 7, 6)
        out = attention_core(q, k, v)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(5)
        expected = torch.matmul(torch.softmax(scores, dim=-1), v)
        torch.testing.assert_close(out, expected)
        self.assertEqual(tuple(out.shape), (2, 3, 4, 6))

    def test_mask_and_all_blocked_rows(self):
        torch.manual_seed(1)
        q = torch.randn(1, 2, 3, 4)
        k = torch.randn(1, 2, 5, 4)
        v = torch.randn(1, 2, 5, 3)
        allowed = torch.tensor(
            [
                [True, True, False, False, False],
                [True, True, True, False, False],
                [False, False, False, False, False],
            ]
        )
        out = attention_core(q, k, v, allowed)
        self.assertEqual(tuple(out.shape), (1, 2, 3, 3))
        scores = q @ k.transpose(-2, -1) / math.sqrt(4)
        manual = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1) @ v
        torch.testing.assert_close(out[:, :, :2], manual[:, :, :2])
        torch.testing.assert_close(out[:, :, 2], torch.zeros(1, 2, 3))

        v2 = v.clone()
        v2[:, :, 3:] += 100.0
        out2 = attention_core(q, k, v2, allowed)
        torch.testing.assert_close(out[:, :, :2], out2[:, :, :2])

    def test_gradients_are_finite(self):
        torch.manual_seed(2)
        q = torch.randn(1, 2, 3, 4, requires_grad=True)
        k = torch.randn(1, 2, 5, 4, requires_grad=True)
        v = torch.randn(1, 2, 5, 3, requires_grad=True)
        out = attention_core(q, k, v)
        out.square().mean().backward()
        for grad in (q.grad, k.grad, v.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))

    def test_invalid_inputs(self):
        q = torch.randn(2, 3, 4, 5)
        with self.assertRaises(ValueError):
            attention_core(q[0], q[0], q[0])
        with self.assertRaises(ValueError):
            attention_core(q, torch.randn(2, 2, 4, 5), q)
        with self.assertRaises(ValueError):
            attention_core(q, torch.randn(2, 3, 4, 6), q)
        with self.assertRaises(ValueError):
            attention_core(q, q, torch.randn(2, 3, 5, 5))
        with self.assertRaises(TypeError):
            attention_core(q, q, q, torch.ones(1, 1, 4, 4))
        with self.assertRaises(ValueError):
            attention_core(q, q, q, torch.ones(2, 3, 4, 4, dtype=torch.bool))


class MultiHeadSelfAttentionTests(unittest.TestCase):
    def test_shape_and_gradients(self):
        torch.manual_seed(0)
        layer = MultiHeadSelfAttention(d_model=12, num_heads=3)
        x = torch.randn(2, 5, 12, requires_grad=True)
        y = layer(x)
        self.assertEqual(tuple(y.shape), (2, 5, 12))
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        for name, parameter in layer.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)

    def test_causal_mask_blocks_future_tokens(self):
        torch.manual_seed(1)
        layer = MultiHeadSelfAttention(d_model=8, num_heads=2)
        x = torch.randn(2, 4, 8)
        mask = causal_allowed_mask(4)
        y = layer(x, mask)
        x2 = x.clone()
        x2[:, 3] += 10.0
        y2 = layer(x2, mask)
        torch.testing.assert_close(y[:, :3], y2[:, :3])
        self.assertGreater(float((y[:, 3] - y2[:, 3]).abs().max()), 1e-4)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(d_model=10, num_heads=3)
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(d_model=0, num_heads=1)
        layer = MultiHeadSelfAttention(d_model=8, num_heads=2)
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 8))
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 4, 7))
        with self.assertRaises(TypeError):
            layer(torch.randn(2, 4, 8), torch.ones(1, 1, 4, 4))


class MaskTests(unittest.TestCase):
    def test_causal_mask_prefill_and_decode(self):
        mask = causal_allowed_mask(4)
        self.assertEqual(tuple(mask.shape), (1, 1, 4, 4))
        expected = torch.tril(torch.ones(4, 4, dtype=torch.bool))[None, None]
        self.assertTrue(bool(torch.equal(mask, expected)))

        decode = causal_allowed_mask(1, source_length=5, past_length=4)
        self.assertTrue(
            bool(torch.equal(decode, torch.ones(1, 1, 1, 5, dtype=torch.bool)))
        )
        chunk = causal_allowed_mask(2, source_length=5, past_length=3)
        expected_chunk = torch.tensor(
            [[[[True, True, True, True, False], [True, True, True, True, True]]]]
        )
        self.assertTrue(bool(torch.equal(chunk, expected_chunk)))

    def test_causal_mask_invalid_args(self):
        with self.assertRaises(ValueError):
            causal_allowed_mask(0)
        with self.assertRaises(ValueError):
            causal_allowed_mask(2, past_length=-1)
        with self.assertRaises(ValueError):
            causal_allowed_mask(2, source_length=1)
        with self.assertRaises(ValueError):
            causal_allowed_mask(2, source_length=2, past_length=1)

    def test_key_padding_mask(self):
        valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
        mask = self_attention_allowed_mask(valid)
        self.assertEqual(tuple(mask.shape), (2, 1, 4, 4))
        expected = causal_allowed_mask(4) & valid[:, None, None, :]
        self.assertTrue(bool(torch.equal(mask, expected)))

        no_causal = self_attention_allowed_mask(valid, causal=False)
        self.assertEqual(tuple(no_causal.shape), (2, 1, 4, 4))
        self.assertTrue(bool(torch.all(no_causal[0, 0, :, 0])))
        self.assertFalse(bool(torch.any(no_causal[0, 0, :, 3])))

        with self.assertRaises(ValueError):
            self_attention_allowed_mask(torch.ones(2, 4))
        with self.assertRaises(ValueError):
            self_attention_allowed_mask(torch.ones(2, 4, dtype=torch.bool), past_length=4)

    def test_padding_keys_do_not_leak(self):
        torch.manual_seed(0)
        layer = MultiHeadSelfAttention(d_model=8, num_heads=2)
        x = torch.randn(2, 4, 8)
        valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
        mask = self_attention_allowed_mask(valid)
        y = layer(x, mask)

        x2 = x.clone()
        x2[0, 3] += 50.0
        x2[1, 1:] += 50.0
        y2 = layer(x2, mask)
        torch.testing.assert_close(y[0, :3], y2[0, :3])
        torch.testing.assert_close(y[1, :1], y2[1, :1])

    def test_all_blocked_core_rows_are_zero(self):
        torch.manual_seed(1)
        q = torch.randn(2, 2, 4, 4)
        k = torch.randn(2, 2, 4, 4)
        v = torch.randn(2, 2, 4, 3)
        blocked = self_attention_allowed_mask(torch.zeros(2, 4, dtype=torch.bool))
        out = attention_core(q, k, v, blocked)
        torch.testing.assert_close(out, torch.zeros_like(out))


class CrossAttentionTests(unittest.TestCase):
    def test_shape_with_dv_neq_d_and_gradients(self):
        torch.manual_seed(0)
        layer = CrossAttention(
            query_dim=12,
            memory_dim=10,
            num_heads=2,
            head_dim=3,
            value_head_dim=4,
        )
        query = torch.randn(2, 3, 12, requires_grad=True)   # L=3
        memory = torch.randn(2, 7, 10, requires_grad=True)  # S=7
        out = layer(query, memory)
        self.assertEqual(tuple(out.shape), (2, 3, 12))
        out.square().mean().backward()
        for grad in (query.grad, memory.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))
        for name, parameter in layer.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)

    def test_memory_padding_is_masked(self):
        torch.manual_seed(1)
        layer = CrossAttention(query_dim=8, memory_dim=6, num_heads=2, head_dim=4)
        query = torch.randn(2, 3, 8)
        memory = torch.randn(2, 5, 6)
        valid = torch.tensor([[True, True, True, True, False], [True, True, True, True, False]])
        mask = valid[:, None, None, :]
        out = layer(query, memory, mask)
        memory2 = memory.clone()
        memory2[:, 4] += 100.0
        out2 = layer(query, memory2, mask)
        torch.testing.assert_close(out, out2)

    def test_invalid_inputs(self):
        layer = CrossAttention(query_dim=8, memory_dim=6, num_heads=2, head_dim=4)
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 3, 7), torch.randn(2, 5, 6))
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 3, 8), torch.randn(2, 5, 7))
        with self.assertRaises(ValueError):
            layer(torch.randn(3, 3, 8), torch.randn(2, 5, 6))
        with self.assertRaises(ValueError):
            CrossAttention(query_dim=0, memory_dim=4, num_heads=2, head_dim=2)


class GQATests(unittest.TestCase):
    def test_expand_kv_heads_order(self):
        k = torch.tensor([[[[10.0]], [[20.0]]]])  # [1, Hkv=2, 1, 1]
        expanded = expand_kv_heads(k, 4)
        self.assertEqual(tuple(expanded.shape), (1, 4, 1, 1))
        self.assertEqual(expanded.flatten().tolist(), [10.0, 10.0, 20.0, 20.0])
        torch.testing.assert_close(expanded, k.repeat_interleave(2, dim=1))
        with self.assertRaises(ValueError):
            expand_kv_heads(k, 3)
        with self.assertRaises(ValueError):
            expand_kv_heads(torch.randn(2, 1, 1), 2)

    def test_grouped_core_matches_explicit_expansion(self):
        torch.manual_seed(0)
        q = torch.randn(2, 4, 3, 5)
        k = torch.randn(2, 2, 7, 5)
        v = torch.randn(2, 2, 7, 6)
        out = grouped_query_attention(q, k, v)
        expected = attention_core(
            q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
        )
        torch.testing.assert_close(out, expected)
        self.assertEqual(tuple(out.shape), (2, 4, 3, 6))

    def test_hkv_equal_hq_matches_mha(self):
        torch.manual_seed(2)
        gqa = GroupedQuerySelfAttention(d_model=16, num_query_heads=4, num_kv_heads=4)
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4)
        mha.load_state_dict(gqa.state_dict())
        x = torch.randn(2, 5, 16)
        torch.testing.assert_close(gqa(x), mha(x))

    def test_layer_shapes_gradients_and_invalid_heads(self):
        torch.manual_seed(3)
        layer = GroupedQuerySelfAttention(d_model=16, num_query_heads=8, num_kv_heads=2)
        x = torch.randn(2, 6, 16, requires_grad=True)
        y = layer(x)
        self.assertEqual(tuple(y.shape), (2, 6, 16))
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        for name, parameter in layer.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)

        with self.assertRaises(ValueError):
            GroupedQuerySelfAttention(d_model=16, num_query_heads=6, num_kv_heads=2)
        with self.assertRaises(ValueError):
            GroupedQuerySelfAttention(d_model=16, num_query_heads=8, num_kv_heads=3)
        with self.assertRaises(ValueError):
            GroupedQuerySelfAttention(d_model=15, num_query_heads=4, num_kv_heads=2)
        with self.assertRaises(ValueError):
            grouped_query_attention(
                torch.randn(1, 3, 2, 4),
                torch.randn(1, 2, 2, 4),
                torch.randn(1, 2, 2, 4),
            )


class KVCacheTests(unittest.TestCase):
    def test_prefill_then_token_decode_matches_full(self):
        torch.manual_seed(0)
        model = CausalSelfAttentionWithCache(d_model=16, num_heads=4)
        sequence = torch.randn(2, 6, 16)
        full_output, full_k, full_v = model(sequence)
        self.assertEqual(tuple(full_output.shape), (2, 6, 16))
        self.assertEqual(tuple(full_k.shape), (2, 4, 6, 4))
        self.assertEqual(tuple(full_v.shape), (2, 4, 6, 4))

        past_k = past_v = None
        step_outputs = []
        for position in range(sequence.shape[1]):
            step_out, past_k, past_v = model(
                sequence[:, position : position + 1], past_k, past_v
            )
            self.assertEqual(tuple(past_k.shape), (2, 4, position + 1, 4))
            self.assertEqual(tuple(past_v.shape), (2, 4, position + 1, 4))
            step_outputs.append(step_out)
        decoded = torch.cat(step_outputs, dim=1)
        torch.testing.assert_close(full_output, decoded, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(full_k, past_k)
        torch.testing.assert_close(full_v, past_v)

    def test_chunked_decode_matches_full(self):
        torch.manual_seed(1)
        model = CausalSelfAttentionWithCache(d_model=16, num_heads=4)
        sequence = torch.randn(2, 8, 16)
        full, _, _ = model(sequence)

        out0, past_k, past_v = model(sequence[:, :3])
        out1, past_k, past_v = model(sequence[:, 3:5], past_k, past_v)
        out2, past_k, past_v = model(sequence[:, 5:], past_k, past_v)
        chunked = torch.cat([out0, out1, out2], dim=1)
        self.assertEqual(tuple(past_k.shape), (2, 4, 8, 4))
        torch.testing.assert_close(full, chunked, rtol=1e-4, atol=1e-5)

    def test_matches_mha_with_causal_mask(self):
        torch.manual_seed(2)
        cache_model = CausalSelfAttentionWithCache(d_model=12, num_heads=3)
        mha = MultiHeadSelfAttention(d_model=12, num_heads=3)
        mha.load_state_dict(cache_model.state_dict())
        x = torch.randn(2, 5, 12)
        cached, _, _ = cache_model(x)
        expected = mha(x, causal_allowed_mask(5))
        torch.testing.assert_close(cached, expected, rtol=1e-5, atol=1e-6)

    def test_invalid_inputs(self):
        model = CausalSelfAttentionWithCache(d_model=12, num_heads=3)
        x = torch.randn(2, 3, 12)
        good = torch.randn(2, 3, 1, 4)
        with self.assertRaises(ValueError):
            model(x, past_k=good)
        with self.assertRaises(ValueError):
            model(x, past_k=good, past_v=torch.randn(2, 3, 2, 4))
        with self.assertRaises(ValueError):
            model(x, past_k=torch.randn(2, 2, 1, 4), past_v=torch.randn(2, 2, 1, 4))
        with self.assertRaises(ValueError):
            model(x, past_k=torch.randn(3, 3, 1, 4), past_v=torch.randn(3, 3, 1, 4))
        with self.assertRaises(ValueError):
            model(x, past_k=torch.randn(2, 3, 1), past_v=torch.randn(2, 3, 1))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 10))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 12))


class PPOTests(unittest.TestCase):
    def test_known_sign_cases_and_valid_mean(self):
        ratios = torch.tensor([[1.5, 1.5, 0.5, 0.5]])
        new_logp = torch.log(ratios)
        old_logp = torch.zeros(1, 4)
        advantage = torch.tensor([[1.0, -1.0, -1.0, 1.0]])
        valid = torch.ones(1, 4, dtype=torch.bool)
        loss = ppo_clipped_policy_loss(new_logp, old_logp, advantage, valid, clip_eps=0.2)
        # terms: 1.2, -1.5, -0.8, 0.5 -> mean -0.15 -> loss +0.15
        torch.testing.assert_close(loss, torch.tensor(0.15))

        partial = valid.clone()
        partial[0, 3] = False
        loss2 = ppo_clipped_policy_loss(
            new_logp, old_logp, advantage, partial, clip_eps=0.2
        )
        torch.testing.assert_close(
            loss2, -torch.tensor([1.2, -1.5, -0.8]).mean()
        )

        empty = torch.zeros(1, 4, dtype=torch.bool)
        self.assertEqual(
            ppo_clipped_policy_loss(new_logp, old_logp, advantage, empty).item(), 0.0
        )

    def test_gradients_follow_branch_selection(self):
        def run(ratio_value, adv_value):
            old = torch.zeros(1, 1)
            new = torch.full((1, 1), math.log(ratio_value), requires_grad=True)
            advantage = torch.full((1, 1), adv_value)
            valid = torch.ones(1, 1, dtype=torch.bool)
            loss = ppo_clipped_policy_loss(new, old, advantage, valid, clip_eps=0.2)
            loss.backward()
            return loss.item(), new.grad.item()

        loss, grad = run(1.5, 1.0)
        self.assertAlmostEqual(loss, -1.2)
        self.assertAlmostEqual(grad, 0.0)   # clipped branch: no gradient

        loss, grad = run(1.5, -1.0)
        self.assertAlmostEqual(loss, 1.5)
        self.assertAlmostEqual(grad, 1.5)   # unclipped: -A * r

        loss, grad = run(0.5, -1.0)
        self.assertAlmostEqual(loss, 0.8)
        self.assertAlmostEqual(grad, 0.0)   # clipped branch: no gradient

        loss, grad = run(0.5, 1.0)
        self.assertAlmostEqual(loss, -0.5)
        self.assertAlmostEqual(grad, -0.5)  # unclipped: -A * r

    def test_invalid_inputs(self):
        logp = torch.zeros(1, 2)
        adv = torch.ones(1, 2)
        valid = torch.ones(1, 2, dtype=torch.bool)
        with self.assertRaises(TypeError):
            ppo_clipped_policy_loss(logp, logp, adv, torch.ones(1, 2))
        with self.assertRaises(ValueError):
            ppo_clipped_policy_loss(logp, logp, adv, torch.ones(1, 3, dtype=torch.bool))
        with self.assertRaises(ValueError):
            ppo_clipped_policy_loss(logp, torch.zeros(1, 3), adv, valid)
        with self.assertRaises(ValueError):
            ppo_clipped_policy_loss(logp, logp, adv, valid, clip_eps=0.0)
        with self.assertRaises(ValueError):
            ppo_clipped_policy_loss(logp, logp, adv, valid, clip_eps=1.0)


class DPOTests(unittest.TestCase):
    @staticmethod
    def _tiny_dpo(**overrides):
        base = dict(
            policy_chosen=torch.zeros(1, 2, 3),
            policy_rejected=torch.zeros(1, 2, 3),
            reference_chosen=torch.zeros(1, 2, 3),
            reference_rejected=torch.zeros(1, 2, 3),
            chosen_ids=torch.tensor([[1, 2]]),
            rejected_ids=torch.tensor([[0, 2]]),
            chosen_mask=torch.tensor([[True, True]]),
            rejected_mask=torch.tensor([[True, True]]),
            beta=0.1,
        )
        base.update(overrides)
        return dpo_loss(**base)

    def test_sequence_logprob_and_masks(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 4, 6)
        ids = torch.tensor([[0, 1, 2, 3], [5, 4, 3, 2]])
        mask = torch.tensor([[False, True, True, True], [True, True, False, False]])
        got = sequence_logprob(logits, ids, mask)
        log_probs = torch.log_softmax(logits, dim=-1)
        token_lp = log_probs.gather(-1, ids[..., None]).squeeze(-1)
        expected = token_lp.masked_fill(~mask, 0.0).sum(dim=-1)
        torch.testing.assert_close(got, expected)
        self.assertEqual(tuple(got.shape), (2,))

        ids_bad = ids.clone()
        ids_bad[~mask] = -100  # masked ids are not range-checked
        torch.testing.assert_close(sequence_logprob(logits, ids_bad, mask), got)
        ids_out_of_range = ids.clone()
        ids_out_of_range[0, 1] = 99  # unmasked position -> error
        with self.assertRaises(ValueError):
            sequence_logprob(logits, ids_out_of_range, mask)

    def test_policy_equal_reference_gives_log2(self):
        torch.manual_seed(1)
        batch, length, vocab = 2, 4, 5
        policy_chosen = torch.randn(batch, length, vocab)
        policy_rejected = torch.randn(batch, length, vocab)
        ids_c = torch.randint(0, vocab, (batch, length))
        ids_r = torch.randint(0, vocab, (batch, length))
        mask = torch.tensor([[False, True, True, True]] * batch)
        loss = dpo_loss(
            policy_chosen=policy_chosen,
            policy_rejected=policy_rejected,
            reference_chosen=policy_chosen.clone(),
            reference_rejected=policy_rejected.clone(),
            chosen_ids=ids_c,
            rejected_ids=ids_r,
            chosen_mask=mask,
            rejected_mask=mask,
            beta=0.1,
        )
        torch.testing.assert_close(loss, torch.log(torch.tensor(2.0)))

    def test_higher_chosen_margin_lowers_loss(self):
        reference_chosen = torch.zeros(1, 2, 3)
        reference_rejected = torch.zeros(1, 2, 3)
        policy_chosen = reference_chosen.clone()
        policy_rejected = reference_rejected.clone()
        policy_chosen[0, 0, 1] = 5.0
        ids_c = torch.tensor([[1, 2]])
        ids_r = torch.tensor([[0, 2]])
        mask = torch.tensor([[True, True]])
        loss = dpo_loss(
            policy_chosen=policy_chosen,
            policy_rejected=policy_rejected,
            reference_chosen=reference_chosen,
            reference_rejected=reference_rejected,
            chosen_ids=ids_c,
            rejected_ids=ids_r,
            chosen_mask=mask,
            rejected_mask=mask,
            beta=0.1,
        )
        self.assertLess(loss.item(), math.log(2.0))
        margin = (
            sequence_logprob(policy_chosen, ids_c, mask)
            - sequence_logprob(reference_chosen, ids_c, mask)
            - sequence_logprob(policy_rejected, ids_r, mask)
            + sequence_logprob(reference_rejected, ids_r, mask)
        )
        self.assertGreater(float(margin), 0.0)

    def test_mask_isolation_and_masked_gradients(self):
        torch.manual_seed(2)
        batch, length, vocab = 2, 3, 5
        policy_c = torch.randn(batch, length, vocab, requires_grad=True)
        policy_r = torch.randn(batch, length, vocab, requires_grad=True)
        ref_c = torch.randn(batch, length, vocab)
        ref_r = torch.randn(batch, length, vocab)
        ids_c = torch.randint(0, vocab, (batch, length))
        ids_r = torch.randint(0, vocab, (batch, length))
        mask_c = torch.tensor([[False, True, True], [True, True, False]])
        mask_r = torch.tensor([[True, True, True], [False, True, True]])
        loss = dpo_loss(
            policy_chosen=policy_c,
            policy_rejected=policy_r,
            reference_chosen=ref_c,
            reference_rejected=ref_r,
            chosen_ids=ids_c,
            rejected_ids=ids_r,
            chosen_mask=mask_c,
            rejected_mask=mask_r,
        )
        loss.backward()
        for grad, mask in (
            (policy_c.grad, mask_c),
            (policy_r.grad, mask_r),
        ):
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertTrue(bool((grad[~mask] == 0).all()))

        # Changing logits only at masked positions must not change the loss.
        policy_c2 = policy_c.detach().clone()
        policy_r2 = policy_r.detach().clone()
        policy_c2[~mask_c] = 7.0
        policy_r2[~mask_r] = -7.0
        loss2 = dpo_loss(
            policy_chosen=policy_c2,
            policy_rejected=policy_r2,
            reference_chosen=ref_c,
            reference_rejected=ref_r,
            chosen_ids=ids_c,
            rejected_ids=ids_r,
            chosen_mask=mask_c,
            rejected_mask=mask_r,
        )
        torch.testing.assert_close(loss.detach(), loss2)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self._tiny_dpo(beta=0.0)
        with self.assertRaises(ValueError):
            self._tiny_dpo(reference_chosen=torch.zeros(1, 3, 3))
        with self.assertRaises(ValueError):
            self._tiny_dpo(chosen_ids=torch.tensor([[1, 9]]))
        with self.assertRaises(ValueError):
            self._tiny_dpo(
                policy_chosen=torch.zeros(0, 2, 3),
                policy_rejected=torch.zeros(0, 2, 3),
                reference_chosen=torch.zeros(0, 2, 3),
                reference_rejected=torch.zeros(0, 2, 3),
                chosen_ids=torch.zeros(0, 2, dtype=torch.long),
                rejected_ids=torch.zeros(0, 2, dtype=torch.long),
                chosen_mask=torch.zeros(0, 2, dtype=torch.bool),
                rejected_mask=torch.zeros(0, 2, dtype=torch.bool),
            )


class GRPOTests(unittest.TestCase):
    def test_balanced_group_gives_zero_policy_loss(self):
        torch.manual_seed(0)
        batch, group, tokens = 2, 4, 3
        logp = torch.randn(batch, group, tokens)
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]])
        mask = torch.ones(batch, group, tokens, dtype=torch.bool)
        total, policy, kl = grpo_loss(logp, logp.clone(), logp.clone(), rewards, mask)
        self.assertAlmostEqual(policy.item(), 0.0, places=5)
        self.assertAlmostEqual(kl.item(), 0.0, places=6)
        self.assertAlmostEqual(total.item(), 0.0, places=5)

    def test_group_of_one_has_no_policy_signal(self):
        new = torch.zeros(1, 1, 2)
        old = torch.zeros(1, 1, 2)
        ref = torch.full((1, 1, 2), -0.1)
        rewards = torch.tensor([[2.0]])
        mask = torch.ones(1, 1, 2, dtype=torch.bool)
        total, policy, kl = grpo_loss(new, old, ref, rewards, mask, kl_coef=0.04)
        self.assertAlmostEqual(policy.item(), 0.0, places=6)
        self.assertGreater(kl.item(), 0.0)
        self.assertAlmostEqual(total.item(), 0.04 * kl.item(), places=6)

    def test_kl_k3_direction(self):
        new_logp = torch.log(torch.tensor([[[0.5, 0.5]]]))
        ref_logp = torch.log(torch.tensor([[[0.9, 0.1]]]))
        rewards = torch.zeros(1, 1)
        mask = torch.ones(1, 1, 2, dtype=torch.bool)
        total, policy, kl = grpo_loss(
            new_logp, new_logp.clone(), ref_logp, rewards, mask, kl_coef=0.04
        )
        expected = 0.5 * (
            (1.8 - math.log(1.8) - 1.0) + (0.2 - math.log(0.2) - 1.0)
        )
        expected_fwd = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
        expected_rev = 0.9 * math.log(0.9 / 0.5) + 0.1 * math.log(0.1 / 0.5)
        self.assertAlmostEqual(kl.item(), expected, places=5)
        self.assertAlmostEqual(kl.item(), expected_fwd, places=5)   # KL(new || ref)
        self.assertGreater(abs(kl.item() - expected_rev), 0.05)     # not KL(ref || new)
        self.assertAlmostEqual(policy.item(), 0.0, places=6)
        self.assertAlmostEqual(total.item(), 0.04 * kl.item(), places=6)

    def test_policy_gradient_with_group_advantage(self):
        new = torch.zeros(1, 2, 1, requires_grad=True)
        old = torch.zeros(1, 2, 1)
        ref = torch.zeros(1, 2, 1)
        rewards = torch.tensor([[0.0, 1.0]])
        mask = torch.ones(1, 2, 1, dtype=torch.bool)
        total, policy, kl = grpo_loss(new, old, ref, rewards, mask, kl_coef=0.04)
        total.backward()
        # A = [-1, 1], ratio = 1, token_count = 2 -> d(policy_loss)/d(new_logp) = -A/2.
        expected = torch.tensor([0.5, -0.5]).reshape(1, 2, 1)
        torch.testing.assert_close(new.grad, expected, rtol=1e-4, atol=1e-4)

    def test_known_policy_value(self):
        new = torch.full((1, 2, 1), math.log(1.5))
        old = torch.zeros(1, 2, 1)
        rewards = torch.tensor([[0.0, 1.0]])  # A = [-1, 1]
        mask = torch.ones(1, 2, 1, dtype=torch.bool)
        total, policy, kl = grpo_loss(new, old, new.clone(), rewards, mask)
        # surrogate terms: min(-1.5, -1.2) and min(1.5, 1.2) -> mean -0.15
        # (the +eps in the advantage denominator makes it 0.1499997, not exactly 0.15)
        self.assertAlmostEqual(policy.item(), 0.15, places=5)
        self.assertAlmostEqual(kl.item(), 0.0, places=6)
        self.assertAlmostEqual(total.item(), 0.15, places=5)

    def test_masked_tokens_are_ignored(self):
        torch.manual_seed(3)
        new = torch.randn(1, 2, 3)
        old = torch.randn(1, 2, 3)
        ref = torch.randn(1, 2, 3)
        rewards = torch.tensor([[0.0, 1.0]])
        mask = torch.tensor([[[True, False, True], [True, True, False]]])
        total1, policy1, kl1 = grpo_loss(new, old, ref, rewards, mask)
        new2, old2, ref2 = new.clone(), old.clone(), ref.clone()
        new2[~mask] = 5.0
        old2[~mask] = -5.0
        ref2[~mask] = 3.0
        total2, policy2, kl2 = grpo_loss(new2, old2, ref2, rewards, mask)
        torch.testing.assert_close(total1, total2)
        torch.testing.assert_close(policy1, policy2)
        torch.testing.assert_close(kl1, kl2)

    def test_invalid_inputs(self):
        new = torch.zeros(1, 2, 1)
        old = torch.zeros(1, 2, 1)
        ref = torch.zeros(1, 2, 1)
        rewards = torch.tensor([[0.0, 1.0]])
        mask = torch.ones(1, 2, 1, dtype=torch.bool)
        with self.assertRaises(ValueError):
            grpo_loss(new, torch.zeros(1, 2, 2), ref, rewards, mask)
        with self.assertRaises(ValueError):
            grpo_loss(new, old, ref, torch.tensor([[0.0]]), mask)
        with self.assertRaises(ValueError):
            grpo_loss(new, old, ref, rewards, torch.ones(1, 2, 1))
        with self.assertRaises(ValueError):
            grpo_loss(new, old, ref, rewards, mask, clip_eps=0.0)
        with self.assertRaises(ValueError):
            grpo_loss(new, old, ref, rewards, mask, kl_coef=-0.1)
        with self.assertRaises(ValueError):
            grpo_loss(new, old, ref, rewards, mask, eps=0.0)
        with self.assertRaises(ValueError):
            grpo_loss(torch.zeros(1, 0, 1), torch.zeros(1, 0, 1), torch.zeros(1, 0, 1),
                      torch.zeros(1, 0), torch.zeros(1, 0, 1, dtype=torch.bool))


class LayerNormAndMLPTests(unittest.TestCase):
    def test_layer_norm_matches_torch(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 5)
        weight = torch.randn(5)
        bias = torch.randn(5)
        ours = layer_norm(x, weight, bias, eps=1e-5)
        expected = F.layer_norm(x, (5,), weight, bias, 1e-5)
        torch.testing.assert_close(ours, expected, rtol=1e-5, atol=1e-5)

    def test_layer_norm_is_per_token(self):
        torch.manual_seed(1)
        weight = torch.randn(5)
        bias = torch.randn(5)
        first = torch.randn(1, 2, 5)
        mixed = torch.randn(2, 2, 5)
        mixed[0] = first[0]
        torch.testing.assert_close(
            layer_norm(first, weight, bias)[0],
            layer_norm(mixed, weight, bias)[0],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_mlp_residual_shape_and_identity_update(self):
        torch.manual_seed(2)
        block = MLPResidualBlock(d_model=12, hidden_dim=24)
        x = torch.randn(2, 5, 12)
        y = block(x)
        self.assertEqual(tuple(y.shape), (2, 5, 12))
        with torch.no_grad():
            block.fc2.weight.zero_()
            block.fc2.bias.zero_()
        torch.testing.assert_close(block(x), x)

    def test_gradients_are_finite(self):
        torch.manual_seed(3)
        block = MLPResidualBlock(d_model=8, hidden_dim=16)
        x = torch.randn(2, 4, 8, requires_grad=True)
        y = block(x)
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        for name, parameter in block.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)

    def test_invalid_inputs(self):
        block = MLPResidualBlock(d_model=8, hidden_dim=16)
        with self.assertRaises(ValueError):
            block(torch.randn(8))
        with self.assertRaises(ValueError):
            block(torch.randn(2, 4, 7))
        with self.assertRaises(ValueError):
            MLPResidualBlock(d_model=0, hidden_dim=4)
        with self.assertRaises(ValueError):
            MLPResidualBlock(d_model=4, hidden_dim=0)
        with self.assertRaises(ValueError):
            layer_norm(torch.randn(2, 4), torch.randn(3), torch.randn(4))
        with self.assertRaises(ValueError):
            layer_norm(torch.randn(2, 4), torch.randn(4), torch.randn(4), eps=0.0)
        with self.assertRaises(TypeError):
            layer_norm(
                torch.ones(2, 4, dtype=torch.long), torch.ones(4), torch.zeros(4)
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
