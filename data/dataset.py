import torch
from typing import List, Tuple


class Solution:
    def batch_loader(
        self,
        raw_dataset: str,
        context_length: int,
        batch_size: int
    ) -> Tuple[List[List[str]], List[List[str]]]:

        # Step 1: Split text into tokens (words)
        tokens = raw_dataset.split()

        # Step 2: Make random sampling reproducible
        torch.manual_seed(0)

        # Step 3: Generate random starting indices
        starts = torch.randint(
            low=0,
            high=len(tokens) - context_length,
            size=(batch_size,)
        )

        X = []
        Y = []

        # Step 4: Create input-target pairs
        for start in starts:
            start = start.item()

            X.append(tokens[start:start + context_length])

            Y.append(tokens[start + 1:start + 1 + context_length])

        return X, Y