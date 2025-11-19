from .llm_mock import LLMParser
from .qaoa_solver import QAOASolver


def main():
    # High-level description of a battery selection task.
    description = (
        "We have 4 candidate battery modules x0..x3. "
        "The goal is to select modules with high capacity and low cost, "
        "with a preference for using at most two modules simultaneously."
    )

    parser = LLMParser()
    problem = parser.parse(description)

    solver = QAOASolver(n_layers=2)
    result = solver.solve(problem)

    print("\n=== QAOA RESULT ===")
    print("Problem:", problem.name)
    print("Description:", problem.description)
    print("Best bitstring:", result.best_bitstring)
    print("QUBO energy:", result.best_energy)


if __name__ == "__main__":
    main()
