import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        h=x
        # print(len(weights))
        for i in range(len(weights)-1):
            print(i) 
            print("w-i", weights[i])
            print("b-i", biases[i])
            h = h @ weights[i] + biases[i]
            print("h", h)
            h = np.maximum(0, h)

        print("h", h)
        print("last weight", weights[-1].T)
        output = h @ weights[-1] + biases[-1]

        return output

