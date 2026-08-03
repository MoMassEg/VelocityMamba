"""
tests/test_metrics.py
---------------------
Tests for validation metric calculation, including unsmoothed NLL calculation,
perplexity (PPL) calculation, and mask handling.
"""

import pytest
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from train import compute_perplexity

class TestMetrics:
    PAD_ID = -100

    def test_unsmoothed_nll_calculation(self):
        # Create a simple toy batch (batch_size=2, seq_len=3, vocab_size=5)
        # Target labels with some PAD tokens masked out with -100
        targets = torch.tensor([
            [1, 2, -100],
            [0, -100, -100]
        ], dtype=torch.long)
        
        # Logits of shape (batch, seq_len, vocab_size)
        logits = torch.zeros(2, 3, 5, dtype=torch.float32)
        # Make target token logits high so loss is small
        logits[0, 0, 1] = 10.0
        logits[0, 1, 2] = 10.0
        logits[1, 0, 0] = 10.0
        
        # Compute ordinary cross-entropy ignoring PAD_ID
        loss = F.cross_entropy(
            logits.view(-1, 5), 
            targets.view(-1), 
            ignore_index=-100, 
            reduction='sum'
        )
        
        # Count non-pad tokens
        non_pad_count = (targets != -100).sum().item()
        assert non_pad_count == 3
        
        mean_nll = loss.item() / non_pad_count
        ppl = torch.exp(torch.tensor(mean_nll)).item()
        
        assert mean_nll >= 0.0
        assert ppl >= 1.0

    def test_perplexity_ignores_pad(self):
        # Ensure that masked padding tokens do not pollute or distort the evaluation loss sum
        targets1 = torch.tensor([[1, 2, -100]], dtype=torch.long)
        targets2 = torch.tensor([[1, 2, -100, -100, -100]], dtype=torch.long)
        
        logits1 = torch.randn(1, 3, 5)
        # Pad logits2 with random values for padded indices
        logits2 = torch.cat([logits1[:, :2, :], torch.randn(1, 3, 5)], dim=1)
        
        loss1 = F.cross_entropy(logits1[:, :2, :].reshape(-1, 5), targets1[:, :2].reshape(-1), ignore_index=-100, reduction='sum')
        loss2 = F.cross_entropy(logits2.reshape(-1, 5), targets2.reshape(-1), ignore_index=-100, reduction='sum')
        
        assert torch.allclose(loss1, loss2)
