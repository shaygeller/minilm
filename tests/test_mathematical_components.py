"""
Unit tests for mathematical components of MiniLM implementation.

Tests ensure the core mathematical operations match the paper's specifications.
"""

import unittest
import torch
import torch.nn.functional as F
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from distillation import MiniLMDistillationLoss
from model import MultiHeadSelfAttention, MiniLMTransformer


class TestMathematicalComponents(unittest.TestCase):
    """Test mathematical correctness of MiniLM components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.device = 'cpu'  # Use CPU for tests
        self.batch_size = 2
        self.seq_len = 10
        self.num_heads = 4
        self.hidden_size = 64
        self.head_dim = self.hidden_size // self.num_heads
        
        # Create sample attention distributions
        self.teacher_attention = torch.softmax(
            torch.randn(self.batch_size, self.num_heads, self.seq_len, self.seq_len), 
            dim=-1
        )
        self.student_attention = torch.softmax(
            torch.randn(self.batch_size, self.num_heads, self.seq_len, self.seq_len), 
            dim=-1
        )
        
        # Create sample value relations  
        self.teacher_value_relation = torch.softmax(
            torch.randn(self.batch_size, self.num_heads, self.seq_len, self.seq_len), 
            dim=-1
        )
        self.student_value_relation = torch.softmax(
            torch.randn(self.batch_size, self.num_heads, self.seq_len, self.seq_len), 
            dim=-1
        )
        
        self.distillation_loss = MiniLMDistillationLoss()
    
    def test_kl_divergence_loss_properties(self):
        """Test KL divergence loss mathematical properties."""
        # Test 1: KL divergence should be non-negative
        kl_loss = self.distillation_loss.kl_divergence_loss(
            self.student_attention, self.teacher_attention
        )
        self.assertGreaterEqual(kl_loss.item(), 0.0, "KL divergence should be non-negative")
        
        # Test 2: KL divergence should be zero when distributions are identical
        identical_loss = self.distillation_loss.kl_divergence_loss(
            self.teacher_attention, self.teacher_attention
        )
        self.assertLess(identical_loss.item(), 1e-5, "KL divergence should be near zero for identical distributions")
        
        # Test 3: KL divergence should be symmetric when computed both ways
        kl_forward = self.distillation_loss.kl_divergence_loss(
            self.student_attention, self.teacher_attention
        )
        kl_backward = self.distillation_loss.kl_divergence_loss(
            self.teacher_attention, self.student_attention
        )
        # Note: KL divergence is not symmetric, but both should be finite and positive
        self.assertTrue(torch.isfinite(kl_forward), "Forward KL should be finite")
        self.assertTrue(torch.isfinite(kl_backward), "Backward KL should be finite")
    
    def test_attention_transfer_loss(self):
        """Test attention transfer loss computation."""
        att_loss = self.distillation_loss.attention_transfer_loss(
            self.student_attention, self.teacher_attention
        )
        
        # Should be non-negative and finite
        self.assertGreaterEqual(att_loss.item(), 0.0, "Attention transfer loss should be non-negative")
        self.assertTrue(torch.isfinite(att_loss), "Attention transfer loss should be finite")
        
        # Should be zero when distributions are identical
        identical_loss = self.distillation_loss.attention_transfer_loss(
            self.teacher_attention, self.teacher_attention
        )
        self.assertLess(identical_loss.item(), 1e-5, "Loss should be near zero for identical distributions")
    
    def test_value_relation_transfer_loss(self):
        """Test value relation transfer loss computation."""
        vr_loss = self.distillation_loss.value_relation_transfer_loss(
            self.student_value_relation, self.teacher_value_relation
        )
        
        # Should be non-negative and finite
        self.assertGreaterEqual(vr_loss.item(), 0.0, "Value relation loss should be non-negative")
        self.assertTrue(torch.isfinite(vr_loss), "Value relation loss should be finite")
        
        # Should be zero when relations are identical
        identical_loss = self.distillation_loss.value_relation_transfer_loss(
            self.teacher_value_relation, self.teacher_value_relation
        )
        self.assertLess(identical_loss.item(), 1e-5, "Loss should be near zero for identical relations")
    
    def test_combined_loss_composition(self):
        """Test that combined loss is sum of individual losses."""
        total_loss, att_loss, vr_loss = self.distillation_loss(
            self.student_attention, self.teacher_attention,
            self.student_value_relation, self.teacher_value_relation
        )
        
        # Total loss should equal sum of component losses
        expected_total = att_loss + vr_loss
        self.assertAlmostEqual(
            total_loss.item(), expected_total.item(), places=5,
            msg="Total loss should equal sum of attention and value relation losses"
        )
    
    def test_value_relation_computation(self):
        """Test value relation computation in MultiHeadSelfAttention."""
        attention = MultiHeadSelfAttention(
            hidden_size=self.hidden_size,
            num_attention_heads=self.num_heads
        )
        
        # Create sample input
        hidden_states = torch.randn(self.batch_size, self.seq_len, self.hidden_size)
        attention.eval()  # Set to evaluation mode to ensure proper normalization
        
        # Forward pass
        context, att_probs, value_relation, values = attention(hidden_states)
        
        # Test output shapes
        self.assertEqual(
            att_probs.shape, 
            (self.batch_size, self.num_heads, self.seq_len, self.seq_len),
            "Attention probabilities should have correct shape"
        )
        self.assertEqual(
            value_relation.shape,
            (self.batch_size, self.num_heads, self.seq_len, self.seq_len),
            "Value relation should have correct shape"
        )
        
        # Test that attention probabilities sum to 1
        att_sums = att_probs.sum(dim=-1)
        expected_sums = torch.ones_like(att_sums)
        self.assertTrue(
            torch.allclose(att_sums, expected_sums, atol=1e-5),
            "Attention probabilities should sum to 1 along last dimension"
        )
        
        # Test that value relations sum to 1 (should be softmax normalized)
        vr_sums = value_relation.sum(dim=-1)
        self.assertTrue(
            torch.allclose(vr_sums, expected_sums, atol=1e-5),
            "Value relations should sum to 1 along last dimension"
        )
    
    def test_minilm_transformer_output_shapes(self):
        """Test MiniLM transformer output shapes."""
        model = MiniLMTransformer(
            vocab_size=1000,
            hidden_size=self.hidden_size,
            num_layers=2,
            num_attention_heads=self.num_heads,
            intermediate_size=self.hidden_size * 4
        )
        
        # Create sample input
        input_ids = torch.randint(0, 1000, (self.batch_size, self.seq_len))
        attention_mask = torch.ones_like(input_ids)
        
        # Forward pass
        hidden_states, pooled_output, att_probs, value_relation, values = model(
            input_ids, attention_mask
        )
        
        # Test output shapes
        self.assertEqual(
            hidden_states.shape,
            (self.batch_size, self.seq_len, self.hidden_size),
            "Hidden states should have correct shape"
        )
        self.assertEqual(
            pooled_output.shape,
            (self.batch_size, self.hidden_size),
            "Pooled output should have correct shape"
        )
        self.assertEqual(
            att_probs.shape,
            (self.batch_size, self.num_heads, self.seq_len, self.seq_len),
            "Last layer attention should have correct shape"
        )
        self.assertEqual(
            value_relation.shape,
            (self.batch_size, self.num_heads, self.seq_len, self.seq_len),
            "Last layer value relation should have correct shape"
        )
    
    def test_gradient_flow(self):
        """Test that gradients flow through the distillation loss."""
        # Create parameters that require gradients
        student_params = torch.randn(
            self.batch_size, self.num_heads, self.seq_len, self.seq_len,
            requires_grad=True
        )
        student_attention = torch.softmax(student_params, dim=-1)
        
        # Compute loss
        loss = self.distillation_loss.attention_transfer_loss(
            student_attention, self.teacher_attention
        )
        
        # Backward pass
        loss.backward()
        
        # Check that gradients exist and are finite
        self.assertIsNotNone(student_params.grad, "Gradients should exist")
        self.assertTrue(
            torch.isfinite(student_params.grad).all(),
            "All gradients should be finite"
        )
        self.assertFalse(
            torch.isnan(student_params.grad).any(),
            "Gradients should not contain NaN"
        )


class TestNumericalStability(unittest.TestCase):
    """Test numerical stability of mathematical operations."""
    
    def setUp(self):
        self.distillation_loss = MiniLMDistillationLoss()
    
    def test_extreme_probability_values(self):
        """Test KL divergence with extreme probability values."""
        batch_size, num_heads, seq_len = 2, 4, 10
        
        # Create distributions with very small probabilities
        small_probs = torch.full((batch_size, num_heads, seq_len, seq_len), 1e-8)
        small_probs = F.softmax(small_probs, dim=-1)
        
        # Create normal distribution
        normal_probs = torch.softmax(torch.randn(batch_size, num_heads, seq_len, seq_len), dim=-1)
        
        # Should not produce NaN or infinite values
        loss = self.distillation_loss.kl_divergence_loss(small_probs, normal_probs)
        self.assertTrue(torch.isfinite(loss), "KL loss should be finite with small probabilities")
        self.assertFalse(torch.isnan(loss), "KL loss should not be NaN with small probabilities")
    
    def test_zero_gradients_handling(self):
        """Test handling of zero gradients and edge cases."""
        batch_size, num_heads, seq_len = 1, 1, 5
        
        # Create uniform distributions (should have minimal gradients)
        uniform_dist = torch.ones((batch_size, num_heads, seq_len, seq_len)) / seq_len
        
        loss = self.distillation_loss.kl_divergence_loss(uniform_dist, uniform_dist)
        self.assertLess(loss.item(), 1e-5, "Loss should be near zero for identical uniform distributions")


if __name__ == '__main__':
    unittest.main()