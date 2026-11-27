# Modelling Glucose Regulation with Proportional–Integral Control

This repository contains two projects from my Special Topics in Mathematical Modelling course at Ontario Tech University. I used a two-variable model to study how glucose regulation responds to changes in initial conditions, constant glucose input, and the rate at which the influence of past glucose deviations fades. Both projects use model simulations.

## Assignment 1 · Numerical experiments

I used a second-order Runge–Kutta method to simulate the model from different starting conditions and parameter values. I used phase portraits and a summary of simulation outcomes to compare which trajectories returned to equilibrium over the simulated time window.

- [Phase portraits](phaseplanes.pdf)
- [Summary of simulation outcomes](observed_outcomes_among_tested_values.pdf)
- [Report](SpcTopics_Assignment1.pdf)
- [Python simulation code](Assignment%201/experiments.py)

To run the experiments from the repository root, install NumPy and Matplotlib and run the following commands in order.

```bash
python -m pip install numpy matplotlib
cd "Assignment 1"
python experiments.py
```

The script writes `glucose_experiments.csv`, `phase_planes.png`, and `outcomes.png` to the assignment folder.

## Assignment 2 · Equilibria and bifurcations

I examined how the model’s equilibria and their stability change as the constant glucose input varies. I used equilibrium diagrams and phase portraits to illustrate the behaviour near saddle-node and Hopf bifurcations for selected parameter values.

- [Equilibrium diagrams](Assignment%202/equilibrium_diagrams.pdf)
- [Report](Assignment%202/SpcTopics_Assignment2.pdf)
- [MATLAB script](Assignment%202/assign2.m)

To generate the figures in MATLAB, open the `Assignment 2` folder and run `assign2.m`.
