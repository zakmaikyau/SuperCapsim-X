---
title: 'SuperCapsim-X: A Deep Learning Framework...'
authors:
  - name: Zakari Abdullahi
...
bibliography: paper.bib  # <--- This line must match your filename exactly!
---tags:
  - Python
  - Supercapacitors
  - LSTM
  - Energy Storage
  - Machine Learning
authors:
  - name: Zakari Abdullahi
    affiliation: 1
affiliations:
  - name: [Your University/Department Name]
    index: 1
date: 7 January 2026
bibliography: paper.bib
---

# Summary
`SuperCapsim-X` is an open-source Python application developed to accelerate the characterization and design of electrochemical double-layer capacitors (EDLCs). By leveraging Long Short-Term Memory (LSTM) recurrent neural networks, the software predicts high-fidelity Galvanostatic Charge-Discharge (GCD) and Cyclic Voltammetry (CV) profiles based on material descriptors such as surface area, pore size, and electrolyte conductivity. 

# Statement of Need
The development of novel energy storage materials is often hindered by the time-intensive nature of physical synthesis and electrochemical testing. While physics-based numerical solvers provide accuracy, their computational cost makes them unsuitable for the high-throughput screening of thousands of material candidates. `SuperCapsim-X` bridges this gap by providing a "Virtual Potentiostat" that delivers near-instantaneous ( <100ms) performance simulations. 

Unlike standard machine learning models that provide static capacity values, `SuperCapsim-X` utilizes a temporal inference engine to generate full voltage-time and current-voltage curves. This allows researchers to visually diagnose kinetic limitations, such as equivalent series resistance (ESR) and diffusion bottlenecks, early in the material design phase.

# Design and Implementation
The software is built on a "Human-in-the-loop" philosophy. The core architecture utilizes `TensorFlow` for LSTM inference and `Streamlit` for a reactive user interface. Key design features include a **Reference Comparison Mode**, which allows users to benchmark new simulations against baseline data, and a **Research Export Module** that generates publication-quality figures and raw CSV data.

# Acknowledgements
The author acknowledges the open-source community for the development of the scientific Python ecosystem.

# References