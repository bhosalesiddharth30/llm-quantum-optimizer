from dataclasses import dataclass

import pennylane as qml
from pennylane import numpy as np
from tqdm import trange

from .schema import QuboProblem


@dataclass
class QAOAResult:
    best_bitstring: np.ndarray
    best_energy: float


class QAOASolver:
    """
    QAOA-based optimizer for small QUBO problems using PennyLane.
    """

    def __init__(self, n_layers: int = 2, seed: int = 42):
        self.n_layers = n_layers
        self.seed = seed

    def _build_cost_hamiltonian(self, problem: QuboProblem) -> qml.Hamiltonian:
        """
        Map QUBO coefficients to a Pauli-Z based cost Hamiltonian.

        We associate:
            Q_ij -> Z_i Z_j term
            h_i  -> Z_i term

        This yields a Hamiltonian whose expectation value is related to
        the underlying discrete objective.
        """
        Q, h = problem.Q, problem.h
        n = problem.num_variables()

        coeffs = []
        ops = []

        # Quadratic terms
        for i in range(n):
            for j in range(n):
                if Q[i, j] != 0.0:
                    coeffs.append(Q[i, j])
                    ops.append(qml.PauliZ(i) @ qml.PauliZ(j))

        # Linear terms
        for i in range(n):
            if h[i] != 0.0:
                coeffs.append(h[i])
                ops.append(qml.PauliZ(i))

        return qml.Hamiltonian(coeffs, ops)

    def solve(self, problem: QuboProblem, steps: int = 60, lr: float = 0.1) -> QAOAResult:
        """
        Optimize QAOA parameters and return the best sampled bitstring
        together with its classical QUBO energy.
        """
        n = problem.num_variables()
        dev = qml.device("default.qubit", wires=n, shots=1000)


        H_cost = self._build_cost_hamiltonian(problem)

        # Initialize QAOA parameters
        rng = np.random.default_rng(self.seed)
        gammas = np.array(rng.uniform(0, 2 * np.pi, self.n_layers), requires_grad=True)
        betas = np.array(rng.uniform(0, 2 * np.pi, self.n_layers), requires_grad=True)

        def _mixer_hamiltonian():
            coeffs = [1.0 for _ in range(n)]
            observables = [qml.PauliX(i) for i in range(n)]
            return qml.Hamiltonian(coeffs, observables)

        H_mixer = _mixer_hamiltonian()

        @qml.qnode(dev)
        def circuit(gammas_, betas_):
            # Initial state |+>^n
            for i in range(n):
                qml.Hadamard(wires=i)

            # QAOA layers
            for layer in range(self.n_layers):
                qml.ApproxTimeEvolution(H_cost, gammas_[layer], 1)
                qml.ApproxTimeEvolution(H_mixer, betas_[layer], 1)

            return qml.expval(H_cost)

        def cost_fn(params):
            g, b = params
            return circuit(g, b)

        params = [gammas, betas]
        opt = qml.GradientDescentOptimizer(stepsize=lr)

        # Parameter optimization
        for _ in trange(steps, desc="Optimizing QAOA", leave=False):
            params = opt.step(cost_fn, params)

        gammas_opt, betas_opt = params

        @qml.qnode(dev)
        def sample_circuit():
            for i in range(n):
                qml.Hadamard(wires=i)
            for layer in range(self.n_layers):
                qml.ApproxTimeEvolution(H_cost, gammas_opt[layer], 1)
                qml.ApproxTimeEvolution(H_mixer, betas_opt[layer], 1)
            return [qml.sample(qml.PauliZ(i)) for i in range(n)]

        # Sample many candidate bitstrings
        z_samples = np.array(sample_circuit())   # shape: (n_qubits, shots)
        # Convert Z eigenvalues (-1, +1) -> bits (0, 1)
        bits_all = ((1 - z_samples) // 2).T      # shape: (shots, n_qubits)

        best_energy = None
        best_bits = None

        # Evaluate classical QUBO energy for each sampled bitstring
        for b in bits_all:
            x = b.astype(float)
            e = float(x @ problem.Q @ x + problem.h @ x)
            if best_energy is None or e < best_energy:
                best_energy = e
                best_bits = b

        return QAOAResult(best_bitstring=best_bits, best_energy=best_energy)

