import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Step 1: Elliptic Wing Baseline
# --------------------------

# Flow + geometry parameters
rho = 1.225       # air density [kg/m^3]
U_inf = 50.0      # freestream velocity [m/s]
b = 10.0          # wingspan [m]
S = 20.0          # wing area [m^2]
AR = b**2 / S     # aspect ratio

# Circulation strength scale (set for desired CL)
alpha = np.deg2rad(5)  # angle of attack [rad]
a0 = 2*np.pi           # airfoil lift curve slope [per rad]
alpha_L0 = 0.0         # zero-lift AoA

# Finite wing correction
a = a0 / (1 + (a0 / (np.pi * AR)))
CL = a * (alpha - alpha_L0)  # finite wing lift coefficient

# Total lift (theory)
q_inf = 0.5 * rho * U_inf**2
L_theory = CL * q_inf * S

# --------------------------
# Spanwise circulation distribution
# --------------------------

# Spanwise coordinate (eta ∈ [-1,1])
N = 200
eta = np.linspace(-1, 1, N)
y = (b/2) * eta

# Elliptic circulation distribution (normalized)
Gamma0 = CL * q_inf * S / (np.pi * rho * U_inf * b)  # scaling constant
Gamma = Gamma0 * np.sqrt(1 - eta**2)

# Local lift per unit span
l_prime = rho * U_inf * Gamma

# Numerical integration for total lift
L_num = np.trapz(l_prime, y)

# Induced drag coefficient (elliptic wing → e = 1)
CDi = CL**2 / (np.pi * AR)
D_induced = CDi * q_inf * S

# --------------------------
# Results
# --------------------------
print(f"Aspect Ratio AR = {AR:.2f}")
print(f"CL (finite wing theory) = {CL:.4f}")
print(f"Lift (theory) = {L_theory:.2f} N")
print(f"Lift (numerical integration) = {L_num:.2f} N")
print(f"Induced Drag Coefficient CDi = {CDi:.5f}")
print(f"Induced Drag = {D_induced:.2f} N")

# --------------------------
# Plots
# --------------------------
plt.figure(figsize=(8,5))
plt.plot(y, Gamma, label="Elliptic circulation Γ(y)")
plt.xlabel("Spanwise location y [m]")
plt.ylabel("Γ(y) [m^2/s]")
plt.title("Elliptic Circulation Distribution")
plt.legend()
plt.grid(True)
plt.show()
