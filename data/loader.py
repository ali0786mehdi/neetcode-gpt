import torch
from torchtyping import TensorType
from typing import Tuple


class Solution:
    def create_batches(
        self,
        data: TensorType[int],
        context_length: int,
        batch_size: int
    ) -> Tuple[TensorType[int], TensorType[int]]:

        # Make random generation reproducible
        torch.manual_seed(0)

        # Generate random starting indices
        starts = torch.randint(
            low=0,
            high=len(data) - context_length,
            size=(batch_size,)
        )

        X = []
        Y = []

        # Build each training example
        for start in starts:
            start = start.item()

            X.append(data[start:start + context_length])

            Y.append(data[start + 1:start + 1 + context_length])

        # Convert list of tensors into one tensor
        X = torch.stack(X)
        Y = torch.stack(Y)

        return X, Y