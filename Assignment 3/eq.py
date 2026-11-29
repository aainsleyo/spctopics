
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

from scipy.optimize import root


# Parameters
ell = 1.0
b = 1.0

# Alpha Values for the bifurcation analysis
alpha_values = np.linspace(0.1, 5.0, 100)


# Define the Models symbolically using sympy (package)
S, I, R, alpha = sp.symbols('S I R alpha')

# Model 1: Linear-to-constant transmission
f1 = S * I / (1 + alpha * I)

F1 = sp.Matrix([
    -f1 + R + ell,
    f1 - 2*I,
    I - R
])

# Model 2: Quadratic-to-linear transmission
f2 = S * I**2 / (1 + alpha * I)

F2 = sp.Matrix([
    -f2 + R + b,
    f2 - 2*I,
    I - R
])

variables = sp.Matrix([S, I, R])

# Calculate Jacobians symbolically
J1_symbolic = F1.jacobian(variables)
J2_symbolic = F2.jacobian(variables)

# Printing the Symbolic Jacobians for both models
print("\nMODEL 1: SYMBOLIC JACOBIAN")
sp.pprint(J1_symbolic)
print("\nMODEL 2: SYMBOLIC JACOBIAN")
sp.pprint(J2_symbolic)

# Convert symbolic expressions into numerical functions
F1_num = sp.lambdify((S, I, R, alpha), F1, 'numpy')
F2_num = sp.lambdify((S, I, R, alpha), F2, 'numpy')

J1_num = sp.lambdify((S, I, R, alpha), J1_symbolic, 'numpy')
J2_num = sp.lambdify((S, I, R, alpha), J2_symbolic, 'numpy')


# Numerically find equilibrium points for both models given a specific alpha value and an initial guess. The function returns the equilibrium point if found, otherwise raises an error.
def find_equilibrium(model, alpha_value, guess):

    if model == 1:
        function = lambda x: np.asarray(
            F1_num(*x, alpha_value), dtype=float
        ).flatten()

    else:
        function = lambda x: np.asarray(
            F2_num(*x, alpha_value), dtype=float
        ).flatten()

    solution = root(function, guess)

    if not solution.success:
        raise RuntimeError(
            f"Equilibrium solver failed: {solution.message}"
        )

    if np.linalg.norm(function(solution.x)) > 1e-7:
        raise RuntimeError("Equilibrium residual is too large.")

    return solution.x


# Loop over alpha values 
equilibria1 = []
equilibria2 = []

stability1 = []
stability2 = []

# Initial guesses for the numerical root solver
guess1 = np.array([2.0, ell, ell])
guess2 = np.array([2.0, b, b])

for alpha_value in alpha_values:

    # Model 1
    eq1 = find_equilibrium(1, alpha_value, guess1)
    guess1 = eq1

    J1 = np.array(J1_num(*eq1, alpha_value), dtype=float)
    eig1 = np.linalg.eigvals(J1)

    equilibria1.append(eq1)
    stability1.append(np.max(np.real(eig1)))

    # Model 2
    eq2 = find_equilibrium(2, alpha_value, guess2)
    guess2 = eq2

    J2 = np.array(J2_num(*eq2, alpha_value), dtype=float)
    eig2 = np.linalg.eigvals(J2)

    equilibria2.append(eq2)
    stability2.append(np.max(np.real(eig2)))


equilibria1 = np.array(equilibria1)
equilibria2 = np.array(equilibria2)

stability1 = np.array(stability1)
stability2 = np.array(stability2)


# Plot the equilibria for both models
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(alpha_values, equilibria1[:, 0], label='S*')
axes[0].plot(alpha_values, equilibria1[:, 1], label='I*')
axes[0].plot(alpha_values, equilibria1[:, 2], label='R*')
axes[0].set_title('Model 1: Equilibria')
axes[0].set_xlabel('Saturation parameter alpha')
axes[0].set_ylabel('Equilibrium population')
axes[0].legend()
axes[0].grid()

axes[1].plot(alpha_values, equilibria2[:, 0], label='S*')
axes[1].plot(alpha_values, equilibria2[:, 1], label='I*')
axes[1].plot(alpha_values, equilibria2[:, 2], label='R*')
axes[1].set_title('Model 2: Equilibria')
axes[1].set_xlabel('Saturation parameter alpha')
axes[1].set_ylabel('Equilibrium population')
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()


# Plot the stability of the equilibria for both models
plt.figure(figsize=(8, 5))

plt.plot(alpha_values, stability1, label='Model 1')
plt.plot(alpha_values, stability2, label='Model 2')

plt.axhline(0, color='black', linestyle='--')

plt.xlabel('Saturation parameter alpha')
plt.ylabel('Maximum real part of eigenvalues')
plt.title('Stability of SIR Equilibria')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# Print selected equilibria and their stability for specific alpha values
for index in [0, 24, 49, 74, 99]:

    a = alpha_values[index]

    print(f"\nalpha = {a:.3f}")

    for model, eq, stability in [
        (1, equilibria1[index], stability1[index]),
        (2, equilibria2[index], stability2[index])
    ]:

        print(f"Model {model}")
        print("Equilibrium [S, I, R]:", eq)
        print("Maximum real eigenvalue:", stability)

        if stability < 0:
            print("Classification: locally asymptotically stable")
        elif stability > 0:
            print("Classification: unstable")
        else:
            print("Classification: requires further analysis")
