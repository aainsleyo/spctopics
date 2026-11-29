# Periodic orbit solver for the modified SIR model. By L. van Veen, Ontario Tech U, 2026.
# MCSC6120/MATH4041 Special Topics: Qualitative Analysis of Dynamical Systems.
import numpy as np
import matplotlib.pyplot as plt

nDof = 3
# u = [ S, I, R]
nPar = 4
# pars [ alpha, b, c, d]

# Time derivatives of the model (non-dimensionalized). In: current state u (float of shape (nDof,)) and parameters p (float of shape (nPar,)).
# Out: derivatives r (float of shape (nDof,))
def rhs(u,p):
    r = np.zeros((nDof,))
    f = u[0]*u[1]**2 / (1.0+p[0]*u[1])
    r[0] = -f + u[2] + p[1]
    r[1] = f - p[2]*u[1] - p[3]*u[1]
    r[2] = p[2]*u[1] - u[2]
    return r

# Jacobian. In: current state u (float of shape (nDof,)) and parameters p (float of shape (nPar,)).
# Out: J (float of shape (nDof,nDof)).
def Jac(u,p):
    J = np.zeros((nDof,nDof))
    dfdu0 = u[1]**2 / (1.0+p[0]*u[1])
    dfdu1 = 2.0*u[0]*u[1] / (1.0+p[0]*u[1])-p[0]*u[0]*u[1]**2 / (1.0+p[0]*u[1])**2
    J[0,0] = -dfdu0
    J[0,1] = -dfdu1
    J[0,2] = 1.0
    J[1,0] = dfdu0
    J[1,1] = dfdu1 - p[2] - p[3]
    J[1,2] = 0.0
    J[2,0] = 0.0
    J[2,1] = p[2]
    J[2,2] = -1.0
    return J

# Runge-Kutta step, computed simultaneously for du/dt=f(u) and for dA/dt=J A.
# In: current state u (float of shape (nDof,)), current matrix A (float of shape (nDof,nDof)),
# time step h (positive float) and parameters p (float of shape (nPar,)).
# Out: new state u (float of shape (nDof,)), new matrix A (float of shape (nDof,nDof)).
def RK2step(u,A,h,p):
    y0 = u
    A0 = A
    f = rhs(y0,p)
    J = Jac(y0,p)
    Q = J@A
    y1 = y0 + 0.5 * h * f
    A1 = A0 + 0.5 * h * Q
    f = rhs(y1,p)
    J = Jac(y1,p)
    Q = J@A1
    y2 = y0 + h * f
    A2 = A0 + h * Q
    return y2,A2

# Compute the right-hand-side of the Newton-Raphson system. First nDof components are (u_final - u_initial), last component is (u^(1)_final - c) and fixes the Poincare plane of intersection.
# In: current state u (float of shape (nDof,)), parameters p (float of shape (nPar,)), current estimate of the period T (positive float),
# value of u[0] on the plane of intersection c (float) and step size h (positive float).
# Out: residual vector R (float of shape (nDof+1,)), final matrix A (float of shape (nDof,nDof)), final state (float of shape (nDof,)), array of shape (nStep,nDof+1) for plotting.
def computeR(u,p,T,c,h):
    # First set h to a value close to its input value but so that T/h is integer:
    nStep = int(T/h)
    h = T/float(nStep)
    # Initialize:
    u0 = u
    t = 0.0
    A = np.identity(nDof)
    # Pre-allocate output array:
    out = np.zeros((nStep+1,nDof+1))
    out[0,:] = [t,u[0],u[1],u[2]]
    # Time-step for approximate period T:
    for step in range(nStep):
        u, A = RK2step(u,A,h,p)
        t += h
        out[step+1,:] = [t,u[0],u[1],u[2]]
    # Allocate residual vector:
    R = np.zeros((nDof+1,))
    # Set residual:
    R[0:nDof,] = u - u0
    R[nDof,] = u[0] - c
    # Return final A and u as well to use in constructing the linear system.
    return R, A, u, out

# Construct the matrix of the Newton-Raphson linear system.
# In: matrix A (float of shape (nDof,nDof)) and state u (float of shape (nDof,)) at the end of the current orbit
# and parameters p (float of shape (nPar,)).
# Out: array of shape (nDof+1,nDof+1) so that the update step dX satisfies DG dX = -R.
def computeDG(A,u,p):
    DG = np.zeros((nDof+1,nDof+1))
    DG[0:nDof,0:nDof] = A - np.identity(nDof)
    f = rhs(u,p)
    DG[0:nDof,nDof] = f
    DG[nDof,0:nDof] = A[0,:]
    DG[nDof,nDof] = f[0]
    return DG

# Set parameters: time step, system parameters.
h = 0.001
p = np.zeros((nPar,))
p[0] = 1.8
p[1] = 1.1
p[2] = 1.0
p[3] = 1.0

# Compute the equilibrium and its spectrum.
ue = np.zeros((nDof,))
ue[0] = (p[2]+p[3])*(p[0]*p[1]+p[3]) / p[1]
ue[1] = p[1]/p[3]
ue[2] = p[1]*p[2]/p[3]
print('eq at S=%f, I=%f, R=%f' % (ue[0],ue[1],ue[2]))
J = Jac(ue,p)
L, V = np.linalg.eig(J)
print('Eigenvalues:')
print(L)

# Set initial values for u and the period T.
u = np.zeros((nDof,))
u[0] = 5.49538189   
u[1] = 1.8309342
u[2] = 1.36563755
T = 8.8

# Fix the Poincare plane of intersection so that the initial point lies in it.
c = u[0] # Poincare plane at u[0]=S=c

# Parameters for Newton iteration.
nNewton = 7
eps_x = 1e-7
eps_f = 1e-7

# Standard Newton-Raphson loop...
conv = False
for Newt in range(nNewton):
    # Compute the residual vector:
    R, A, uf, out = computeR(u,p,T,c,h)
    # Compute the Jacobian for this system:
    DF = computeDG(A,uf,p)
    # Sove for the update step:
    dX = np.linalg.solve(DF,-R)
    # Apply this step to both the state u and the period T:
    u[0:nDof,] += dX[0:nDof]
    T += dX[nDof]
    # Compute the error and residual and test for convergence:
    err = np.linalg.norm(dX,2)
    res = np.linalg.norm(R,2)
    print("step %d residual=%e error=%e" % (Newt,res,err))
    if res < eps_f and err < eps_x:
        conv = True
        break
if conv:
    print("Convergence!")
    print("period = %f" % (T))
    # Print the multipliers (e.g. eigenvalues of the monodromy matrix). Note that one must equal 1!
    mu, V = np.linalg.eig(A)
    print("multipliers:")
    print(mu)
    # Plot S, I and R along the orbit:
    plt.plot(out[:,0],out[:,1],'-r',label='S')
    plt.plot([0,T],[c,c],'-k',label='S-c=0')
    plt.plot(out[:,0],out[:,2],'-b',label='I')
    plt.plot(out[:,0],out[:,3],'-g',label='R')
    plt.legend()
    plt.xlim([0,T])
    plt.show()
