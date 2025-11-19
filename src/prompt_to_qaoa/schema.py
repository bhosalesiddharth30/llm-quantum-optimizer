from dataclasses import dataclass
import numpy as np


@dataclass
class QuboProblem:
    """
    Quadratic Unconstrained Binary Optimization (QUBO) model:

        E(x) = x^T Q x + h^T x

    with x in {0,1}^n.
    """
    name: str
    description: str
    Q: np.ndarray
    h: np.ndarray

    def num_variables(self) -> int:
        return self.Q.shape[0]
