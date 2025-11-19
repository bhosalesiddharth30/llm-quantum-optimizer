import numpy as np
from .schema import QuboProblem


class LLMParser:
    """
    Language-driven interface that converts a natural-language description
    into a structured QUBO problem.

    In a thesis or production setting, this class can be replaced or extended
    with a real LLM backend (e.g. GPT-4/5 via API).
    """

    def parse(self, text: str, name: str = "battery_optimization") -> QuboProblem:
        """
        Interpret a high-level description and construct a QUBO model.

        For this implementation, we model a 4-variable battery selection problem:
        - x_i = 1 if battery module i is selected
        - objective balances capacity reward, cost penalty, and a soft constraint
          that prefers selecting at most two modules.
        """
        n = 4  # four decision variables x0..x3

        # Quadratic penalty encouraging sparsity ("at most ~2 modules").
        Q = np.zeros((n, n))
        penalty = 2.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    Q[i, j] += penalty

        # Linear term combining capacity reward and cost penalty.
        capacities = np.array([0.9, 0.8, 0.6, 0.5])
        costs = np.array([0.6, 0.4, 0.3, 0.2])

        # More negative values are preferred when minimizing.
        h = -1.5 * capacities + costs

        return QuboProblem(
            name=name,
            description=text,
            Q=Q,
            h=h,
        )
