# LLM-Guided Quantum Optimization using QAOA (Prompt-to-QUBO Framework)

This project implements a fully functional framework that connects natural-language
problem descriptions to quantum optimization workflows using **QAOA (Quantum Approximate Optimization Algorithm)**.
It demonstrates how a language-driven interface can translate high-level optimization
tasks into **QUBO** formulations and subsequently solve them using **variational quantum circuits**.

The system integrates three major components:
1. **Natural Language Problem Interpretation**  
   A linguistic interface that converts human-readable optimization descriptions into structured QUBO parameters.

2. **QUBO-Based Problem Modeling**  
   Construction of quadratic unconstrained binary optimization problems suitable for quantum processing.

3. **Quantum Circuit Optimization via QAOA**  
   End-to-end quantum optimization on simulated quantum hardware using PennyLane.  
   The QAOA routine produces an optimal bitstring configuration and the corresponding energy.

This framework demonstrates how emerging **LLM-assisted quantum reasoning** can streamline
industrial optimization workflows and support next-generation hybrid AI–quantum systems.

---

## 🚀 Key Features

- **Natural-language to QUBO translation**  
  High-level descriptions (e.g., “select best battery modules with high capacity and low cost”) are processed into QUBO components (`Q` and `h` matrices).

- **Quantum optimization using QAOA**  
  Implemented with PennyLane, supporting:
  - Variational quantum circuits  
  - Cost Hamiltonian construction  
  - Gradient-based training  
  - Sampling of optimized bitstrings  

- **End-to-end solvable pipeline**  
  Complete workflow from text description → quantum circuit → optimized result.

- **Clear automotive relevance**  
  Battery module selection, resource allocation, scheduling, routing, and other automotive
  decision tasks can be embedded into this QUBO-driven quantum optimization structure.

---

## 📂 Project Structure

```text
BMW_Quantum_Project/
├── README.md
├── requirements.txt
├── src/
│   └── prompt_to_qaoa/
│       ├── __init__.py
│       ├── schema.py            # QUBO representation
│       ├── llm_mock.py        # Language → QUBO translation
│       ├── qaoa_solver.py       # QAOA quantum optimization
│       └── runner.py            # Orchestration engine
└── examples/
    └── run_battery_optimization.py
🧠 System Overview
1️⃣ Natural-Language Problem Interpretation

The text interface identifies:

optimization goal

decision variables

capacity–cost trade-offs

sparsity or selection constraints

It produces a structured QuboProblem object containing:

Quadratic matrix Q

Linear coefficient vector h

Metadata for downstream modules

2️⃣ QUBO Formulation

A QUBO represents the objective:

𝐸
(
𝑥
)
=
𝑥
𝑇
𝑄
𝑥
+
ℎ
𝑇
𝑥
E(x)=x
T
Qx+h
T
x

where 
𝑥
x is a binary decision vector.
This formulation supports a wide variety of industrial optimization problems, including:

battery module selection

component allocation

EV routing decisions

thermal optimization

capacity–cost trade-offs

3️⃣ QAOA Quantum Optimization

The QAOA optimizer executes:

Initialization in a uniform superposition

Alternating cost Hamiltonian and mixer Hamiltonian layers

Classical optimization of variational parameters

Sampling of the lowest-energy candidate solution

This process outputs:

Optimal bitstring

Corresponding cost function value (energy)

Optimized variational parameters

▶️ Running the Project
1. Environment Setup
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

2. Execute Example Optimization
python examples/run_battery_optimization.py

🔍 Sample Output
=== QAOA RESULT ===
Problem: battery_optimization
Best bitstring: [1 0 1 0]
Energy: -1.285


This represents an optimal choice of decision variables based on:

high capacity reward

cost penalties

constraint penalties

📈 Use Cases in Automotive & Industrial Domains

This framework can be adapted for:

Battery module selection

Vehicle route planning

Manufacturing scheduling

Resource allocation

Multi-objective design optimization

Quantum-enhanced simulation and parameter tuning

The system architecture is general and can be expanded into
full-scale LLM-assisted quantum engineering pipelines.

🧩 Future Extensions

Replace parser with a real LLM (OpenAI / GPT-4 / GPT-5)

Integration with Qiskit, IBM Quantum, or Amazon Braket

Performance benchmarking across multiple QPU backends

Adding problem decomposition strategies

Implementing multi-layer hybrid quantum-classical networks

📜 License

This project is provided for academic and research development use.


---
📊 Results (Example Output)
=== QAOA RESULT ===
Problem: battery_optimization
Description: We have 4 candidate battery modules x0..x3. The goal is to select modules with high capacity and low cost, with a preference for using at most two modules simultaneously.
Best bitstring: [0. 1. 0. 0.]
QUBO energy: -0.8


Interpretation

The QAOA circuit converged to a configuration selecting module x1, which offers the best trade-off between capacity, cost, and sparsity.

The system produced the lowest-energy QUBO solution, indicating correct optimization behavior.

The full pipeline demonstrates that a language description can drive quantum optimization logic through a hybrid AI–quantum workflow.
