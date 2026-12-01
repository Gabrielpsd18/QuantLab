"""Context-dependent mixture of expert probabilities with an abstention channel."""
import numpy as np
import torch
from torch import nn


class NeuralGate(nn.Module):
    def __init__(self, contexts, experts):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(contexts, 64), nn.ReLU(), nn.Linear(64, experts + 1))

    def forward(self, context, probabilities, active):
        logits = self.network(context)
        # The last expert is always available and represents a neutral forecast.
        mask = torch.cat([active, torch.ones_like(active[:, :1])], dim=1)
        weights = logits.masked_fill(~mask, -torch.inf).softmax(dim=1)
        values = torch.cat([probabilities, torch.full_like(probabilities[:, :1], 0.5)], dim=1)
        return (weights * values).sum(dim=1), weights

    def fit_gate(self, x, p, mask, y):
        tensors = self.inputs(x, p, mask)
        labels = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.003)
        for _ in range(30):
            pred, weights = self(*tensors)
            entropy_term = (weights * weights.clamp_min(1e-8).log()).sum(1).mean()
            loss = nn.functional.binary_cross_entropy(pred, labels) + 0.005 * entropy_term
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return self

    @staticmethod
    def inputs(x, p, mask):
        return (torch.tensor(np.asarray(x), dtype=torch.float32),
                torch.tensor(p, dtype=torch.float32), torch.tensor(mask, dtype=torch.bool))

