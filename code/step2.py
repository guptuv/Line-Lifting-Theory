
"""
Step 2 — PINN Skeleton for Prandtl Lifting-Line (Elliptic Wing baseline)
Author: ChatGPT
Description:
- Learns spanwise circulation Γ(η) on η in [-1, 1] (η = 2y/b)
- Enforces tip boundary condition Γ(±1)=0 by construction
- Physics-informed losses (choose/weight as needed):
    * Lift consistency vs target C_L
    * Elliptic optimality via Fourier coefficients (penalize A_{n>1})
    * Optional downwash uniformity (elliptic check)
- Includes: analytic baseline for comparison, plotting helpers
Dependencies: numpy, torch, matplotlib
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# =========================
# 0) Problem Setup
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Flow + geometry parameters
rho = 1.225       # kg/m^3
U_inf = 50.0      # m/s
b = 10.0          # m (wingspan)
S = 20.0          # m^2 (area)
AR = b**2 / S     # aspect ratio

# Airfoil/wing lift curve
alpha_deg = 5.0            # angle of attack [deg]
alpha = math.radians(alpha_deg)
a0 = 2*math.pi             # airfoil lift curve slope [1/rad]
alpha_L0 = 0.0             # zero-lift AoA [rad]

# Finite-wing lift slope (Prandtl correction)
a = a0 / (1.0 + (a0 / (math.pi * AR)))
CL_target = a * (alpha - alpha_L0)  # target finite-wing CL for baseline

q_inf = 0.5 * rho * U_inf**2

# Analytic elliptic circulation scaling (for comparison only)
# Gamma(eta) = Gamma0 * sqrt(1 - eta^2), where:
Gamma0 = CL_target * q_inf * S / (math.pi * rho * U_inf * b)


# =========================
# 1) PINN Model
# =========================

class MLP(nn.Module):
    def __init__(self, in_dim=1, out_dim=1, width=64, depth=3, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class GammaPINN(nn.Module):
    """
    Predicts unconstrained g(eta), then enforces tip BC:
      Gamma(eta) = sqrt(1 - eta^2) * g(eta)
    """
    def __init__(self, width=64, depth=3):
        super().__init__()
        self.core = MLP(1, 1, width=width, depth=depth)

    def forward(self, eta):
        g = self.core(eta)
        # enforce Γ(±1)=0
        return torch.sqrt(torch.clamp(1.0 - eta**2, min=0.0)) * g


# =========================
# 2) Fourier Utilities
# =========================

def eta_to_theta(eta: torch.Tensor):
    """
    Classical mapping: y = (b/2) cos(theta) => eta = 2y/b = cos(theta)
    theta in (0, pi), eta in [-1, 1]
    """
    # Clamp for numerical safety
    eta_clamped = torch.clamp(eta, -1.0, 1.0)
    return torch.arccos(eta_clamped)

def fourier_projection_A(Gamma_fn, N_modes: int, N_quad: int = 1024):
    """
    Least-squares projection of Γ(θ) onto sin(nθ), n=1..N
      Γ(θ) ≈ 2 b U_inf * sum_{n=1}^N A_n sin(nθ)
    Returns: A (N,), theta (N_quad,), Gamma_theta (N_quad,)
    """
    # Quadrature points in theta
    # Avoid endpoints 0, pi to prevent singularities at sin(theta)=0
    eps = 1e-6
    theta = torch.linspace(eps, math.pi - eps, N_quad, device=device).reshape(-1, 1)
    eta = torch.cos(theta)

    with torch.set_grad_enabled(True):
        Gamma_eta = Gamma_fn(eta)                  # Γ(η)
        Gamma_theta = Gamma_eta                    # same values, just reparametrized

    # Build basis matrix B_ij = sin((j+1) * theta_i)
    B = torch.sin(theta * torch.arange(1, N_modes+1, device=device).reshape(1, -1))
    # Fit A in least squares: Gamma_theta ≈ 2 b U_inf * B @ A
    # => A = (2 b U)^-1 * B^+ * Gamma_theta
    # Use normal equations with small ridge
    lam = 1e-10
    BtB = B.T @ B + lam * torch.eye(N_modes, device=device)
    BtG = B.T @ Gamma_theta
    A = torch.linalg.solve(BtB, BtG) / (2.0 * b * U_inf)  # shape (N_modes, 1)
    return A.squeeze(1), theta.squeeze(1), Gamma_theta.squeeze(1)

def induced_coeffs_from_A(A: torch.Tensor, AR: float):
    """
    From classical Fourier series:
      C_L = π AR A_1
      C_Di = π AR sum_{n=1}^∞ n A_n^2
    Returns (CL_hat, CDi_hat)
    """
    n = torch.arange(1, A.shape[0]+1, device=A.device, dtype=A.dtype)
    CL_hat = math.pi * AR * A[0]
    CDi_hat = math.pi * AR * torch.sum(n * (A**2))
    return CL_hat, CDi_hat


# =========================
# 3) Training Data / Collocation
# =========================

def make_collocation(Nc: int = 256, strategy: str = "chebyshev"):
    if strategy == "uniform":
        eta = torch.linspace(-1.0, 1.0, Nc, device=device).reshape(-1, 1)
    elif strategy == "chebyshev":
        # Chebyshev nodes mapped to [-1,1]
        k = torch.arange(1, Nc+1, device=device)
        eta = torch.cos((2*k - 1) * math.pi / (2*Nc)).reshape(-1, 1)
    else:
        raise ValueError("Unknown strategy")
    return eta.requires_grad_(True)

# Analytic reference for plotting (not used in loss)
def analytic_gamma(eta_np: np.ndarray):
    return Gamma0 * np.sqrt(np.clip(1.0 - eta_np**2, 0.0, None))


# =========================
# 4) Losses
# =========================

def loss_lift_consistency(Gamma_fn, CL_target, S, b, rho, U_inf, N_int=1024):
    """
    Enforce: CL_hat matches CL_target
      L = rho U ∫ Γ dy,  CL = L / (q_inf S)
      with y = (b/2) * eta, dy = (b/2) dη
    """
    eta = torch.linspace(-1.0, 1.0, N_int, device=device).reshape(-1, 1)
    Gamma = Gamma_fn(eta)
    dy_deta = b / 2.0
    L_hat = rho * U_inf * torch.trapz(Gamma.squeeze(1), eta.squeeze(1)) * dy_deta
    q_inf_t = 0.5 * rho * U_inf**2
    CL_hat = L_hat / (q_inf_t * S)
    return (CL_hat - CL_target)**2, CL_hat.detach()

def loss_elliptic_optimality(Gamma_fn, N_modes=9):
    """
    Penalize non-elliptic modes: sum_{n>1} n A_n^2
    (minimizing this encourages A_{n>1} -> 0, i.e., elliptic Γ)
    """
    A, _, _ = fourier_projection_A(Gamma_fn, N_modes=N_modes)
    n = torch.arange(1, N_modes+1, device=device, dtype=A.dtype)
    penalty = torch.sum(n[1:] * (A[1:]**2))
    return penalty, A.detach()

def loss_downwash_uniformity(Gamma_fn, N_modes=9):
    """
    Optional: encourage constant induced angle α_i(θ) along the span for elliptic case.
    α_i(θ) ∝ sum n A_n sin(nθ) / sin(θ) with weights n (up to scaling).
    We minimize Var[α_i(θ)].
    """
    A, theta, _ = fourier_projection_A(Gamma_fn, N_modes=N_modes)
    # α_i(θ) ~ sum n A_n sin(nθ) * n / sinθ
    n = torch.arange(1, N_modes+1, device=device, dtype=A.dtype).reshape(1, -1)
    B = torch.sin(theta.reshape(-1, 1) * torch.arange(1, N_modes+1, device=device).reshape(1, -1))
    numer = (B * (n * A.reshape(1, -1))).sum(dim=1)
    denom = torch.sin(theta)  # avoid endpoints already
    alpha_i = numer / denom
    return torch.var(alpha_i), alpha_i.detach()


# =========================
# 5) Train
# =========================

def train_pinn(
    epochs=4000,
    lr=1e-3,
    Nc=256,
    lambda_lift=1.0,
    lambda_modes=1e-2,
    lambda_downwash=0.0,
    N_modes=9,
    print_every=500,
):
    model = GammaPINN(width=64, depth=3).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    # Collocation points (not strictly needed for current losses, placeholder for future)
    eta_col = make_collocation(Nc, "chebyshev")

    history = {
        "loss": [], "lift": [], "modes": [], "downwash": [], "CL_hat": [], "CDi_hat": []
    }

    for ep in range(1, epochs+1):
        opt.zero_grad()

        # Define a closure for projection
        Gamma_fn = lambda e: model(e)

        # Loss 1: Lift consistency
        L_lift, CL_hat = loss_lift_consistency(Gamma_fn, CL_target, S, b, rho, U_inf)

        # Loss 2: Elliptic optimality via Fourier modes
        L_modes, A_det = loss_elliptic_optimality(Gamma_fn, N_modes=N_modes)

        # Loss 3: Downwash uniformity (optional)
        L_dw, _ = loss_downwash_uniformity(Gamma_fn, N_modes=N_modes) if lambda_downwash > 0 else (torch.tensor(0.0, device=device), None)

        # Combine
        loss = lambda_lift * L_lift + lambda_modes * L_modes + lambda_downwash * L_dw
        loss.backward()
        opt.step()

        # Diagnostics: CL, CDi from A
        with torch.no_grad():
            A_now, _, _ = fourier_projection_A(Gamma_fn, N_modes=N_modes)
            CL_proj, CDi_proj = induced_coeffs_from_A(A_now, AR)

        # Log
        history["loss"].append(float(loss.item()))
        history["lift"].append(float(L_lift.item()))
        history["modes"].append(float(L_modes.item()))
        history["downwash"].append(float(L_dw.item()) if lambda_downwash > 0 else 0.0)
        history["CL_hat"].append(float(CL_proj.item()))
        history["CDi_hat"].append(float(CDi_proj.item()))

        if ep % print_every == 0 or ep == 1:
            print(f"[{ep:5d}] loss={loss.item():.4e} | L_lift={L_lift.item():.3e} | L_modes={L_modes.item():.3e} | CL_proj={CL_proj:.5f} (target {CL_target:.5f}) | CDi_proj={CDi_proj:.6f}")

    return model, history

def evaluate_and_plot(model):
    # Plot predicted Γ(η) vs analytic
    eta_np = np.linspace(-1, 1, 400)
    eta_t = torch.from_numpy(eta_np).float().to(device).reshape(-1, 1)
    with torch.no_grad():
        Gamma_pred = model(eta_t).cpu().numpy().squeeze()

    Gamma_ana = analytic_gamma(eta_np)

    # Compute CL and CDi from Fourier projection
    Gamma_fn = lambda e: model(e)
    A, _, _ = fourier_projection_A(Gamma_fn, N_modes=15)
    CL_hat, CDi_hat = induced_coeffs_from_A(A, AR)

    # Theory CDi for elliptic wing (e=1)
    CDi_theory = CL_target**2 / (math.pi * AR)

    print("\n---- Evaluation ----")
    print(f"CL (proj)      = {CL_hat.item():.6f} | target = {CL_target:.6f}")
    print(f"CDi (proj)     = {CDi_hat.item():.6f} | theory (elliptic) = {CDi_theory:.6f}")

    # Plot Γ
    plt.figure(figsize=(7,5))
    plt.plot(eta_np, Gamma_ana, label="Analytic Γ(η) (elliptic)")
    plt.plot(eta_np, Gamma_pred, '--', label="PINN Γ(η)")
    plt.xlabel("η = 2y/b")
    plt.ylabel("Γ(η) [m^2/s]")
    plt.title("Spanwise Circulation")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot training curves (if available)
    # Users can pass history to this section if needed

def check_residuals(model, N_modes=9, N_test=200):
    """
    Compute residuals of Prandtl’s lifting-line equation at random θ points.
    For elliptic wing, only A1 should survive → residual ~ 0.
    """
    # Random test θ points (avoid 0 and π)
    theta = torch.linspace(1e-3, math.pi-1e-3, N_test, device=device).reshape(-1,1)
    eta = torch.cos(theta)

    with torch.no_grad():
        Gamma = model(eta)

    # Project to Fourier basis
    A, _, _ = fourier_projection_A(lambda e: model(e), N_modes=N_modes)

    # Reconstruct Gamma from Fourier expansion
    B = torch.sin(theta * torch.arange(1, N_modes+1, device=device).reshape(1,-1))
    Gamma_recon = 2*b*U_inf * (B @ A.reshape(-1,1))

    # Residual = predicted Γ - reconstructed Γ
    residuals = Gamma - Gamma_recon

    max_res = torch.max(torch.abs(residuals)).item()
    mean_res = torch.mean(torch.abs(residuals)).item()

    print(f"Residual check: mean = {mean_res:.3e}, max = {max_res:.3e}")
    return residuals.detach().cpu().numpy(), theta.detach().cpu().numpy()


if __name__ == "__main__":
    # Quick demo training (short for speed). Increase epochs for better fit.
    model, history = train_pinn(
        epochs=10000,       # try 4000–8000 for tighter match
        lr=1e-3,
        Nc=256,
        lambda_lift=1.0,
        lambda_modes=5e-3,
        lambda_downwash=0.0,
        N_modes=11,
        print_every=300
    )
    evaluate_and_plot(model)
        # =========================
    # Plot training history
    # =========================
    epochs = range(1, len(history["loss"])+1)

    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, history["loss"], label="Total loss")
    plt.plot(epochs, history["lift"], label="Lift loss")
    plt.plot(epochs, history["modes"], label="Mode penalty")
    if any(v != 0 for v in history["downwash"]):
        plt.plot(epochs, history["downwash"], label="Downwash penalty")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Components")
    plt.legend()
    plt.grid(True)

    plt.subplot(1,2,2)
    plt.plot(epochs, history["CL_hat"], label="Predicted CL")
    plt.hlines(CL_target, 1, len(epochs), colors='r', linestyles='--', label="Target CL")
    plt.plot(epochs, history["CDi_hat"], label="Predicted CDi")
    CDi_theory = CL_target**2 / (math.pi * AR)
    plt.hlines(CDi_theory, 1, len(epochs), colors='g', linestyles='--', label="Theory CDi (elliptic)")
    plt.xlabel("Epoch")
    plt.ylabel("Coefficient value")
    plt.title("CL and CDi during training")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

        # Residual check
    residuals, theta = check_residuals(model, N_modes=11, N_test=300)

    # Plot residuals
    plt.figure(figsize=(6,4))
    plt.plot(theta, residuals, '.-')
    plt.xlabel("θ [rad]")
    plt.ylabel("Residual Γ difference")
    plt.title("Prandtl Equation Residuals")
    plt.grid(True)
    plt.show()


