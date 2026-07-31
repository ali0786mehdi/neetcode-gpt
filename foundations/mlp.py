import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(
        self,
        x: NDArray[np.float64],
        weights: List[NDArray[np.float64]],
        biases: List[NDArray[np.float64]]
    ) -> NDArray[np.float64]:

    # Current activation starts as the input
        output = x

    # Iterate through all layers
        for i in range(len(weights)):

        # Linear transformation
            output = np.dot(output, weights[i]) + biases[i]

        # Apply ReLU only to hidden layers
            if i != len(weights) - 1:
                output = np.maximum(0, output)

    # Round output to 5 decimal places
        return np.round(output, 5)
