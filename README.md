# Transforming Post-Silicon Root Cause Analysis with Cognitive AI

This project introduces a sophisticated **Cognitive AI Framework** designed to accelerate the Post-Silicon Root Cause Analysis (RCA) process. By integrating structural knowledge with probabilistic reasoning and symbolic logic, this system transforms traditional 6-hour manual log parsing into a 30-minute automated engineering prescription.



##  Project Highlights
* **Data Integration Layer (Knowledge Graph)**: Unifies heterogeneous and siloed data (ATE failure reports, DFT scan chain diagnosis, and Fab process logs) into a unified causal hierarchy.
* **Reasoning Layer (Bayesian + Neuro-Symbolic)**: Employs Bayesian Networks for probabilistic defect localization, cross-verified by Logic Tensor Networks (LTN) against hard design rules to ensure **Zero-Hallucination**.
* **Actionable Insights Engine**: Leverages SBERT semantic retrieval to match verified defects with historical cases, auto-generating precise equipment set-point recommendations.

##  Technical Architecture
1.  **KG Layer**: Entity & Relation Extraction using SVD-backed causal hierarchies.
2.  **Inference Layer**: Bayesian posterior probability calculation (e.g., $P(\text{Root Cause} | \text{Evidence})$).
3.  **Verification Layer**: Real-time Design Rule Check (DRC) validation using fuzzy logic predicates.
4.  **Retrieval Layer**: SBERT-based cosine similarity search for historical resolution matching.



##  Key Specifications
* **Data**: Synthetic ATE/DFT/Foundry datasets by Claude.ai with realistic semiconductor parameters.
* **Development**: Full system orchestration & Python demo with high-efficiency Vibe Coding.
* **Core**: Proprietary Bayesian + Neuro-Symbolic models (no third-party tools).

##  Projected Business Impact
* **Efficiency**: 92% reduction in diagnostic time (from 6 hours to 30 minutes).
* **Yield Learning**: Converts unstructured logs into a verifiable Knowledge Base to prevent recurring failures.
* **Trustworthy AI**: Provides explainable, physics-based decision paths compliant with semiconductor industry standards.

##  Repository Structure
* `kg_layer.py`: Knowledge Graph construction and SVD analysis.
* `bayesian_inference.py`: Probabilistic causal reasoning engine.
* `neuro_symbolic_verify.py`: Logic Tensor Network for rule verification.
* `semantic_retrieval.py`: SBERT-based fix action recommender.
* `visualization.py`: Interactive Pyvis-based causal chain mapping.

---
© 2026 Vincent Huang. All rights reserved.