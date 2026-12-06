import unittest

import torch

from model.gpt import GPT
from train import Solution


class TrainingTest(unittest.TestCase):
    def test_next_token_loss_reaches_embeddings(self):
        model = GPT(4, 8, 16, 1, 2)
        Solution().train(model, torch.arange(64) % 4, 1, 8, 4, 0.001)
        self.assertGreater(model.token_embedding.weight.grad.abs().sum().item(), 0)

        model.eval()
        tokens = torch.tensor([[0, 1, 2]])
        expected = torch.round(model.logits(tokens) * 10000) / 10000
        torch.testing.assert_close(model(tokens), expected)
