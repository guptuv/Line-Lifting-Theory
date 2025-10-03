import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rho = 1.225
U_inf = 50.0
b = 10.0
S = 20.0
AR = b**2 / S

alpha_deg = 5.0
alpha = math.radians(alpha_deg)
a0 = 2*math.pi
alpha_L0 = 0.0

a = a0 / (1.0 + (a0 / (math.pi * AR)))
CL_target = a * (alpha - alpha_L0)

q_inf = 0.5 * rho * U_inf**2

Gamma0 = CL_target * q_inf * S / (math.pi * rho * U_inf * b)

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
    def __init__(self, width=64, depth=3):
        super().__init__()
        self.core = MLP(1, 1, width=width, depth=depth)

    def forward(self, eta):
        g = self.core(eta)
        return torch.sqrt(torch.clamp(1.0 - eta**2, min=0.0)) * g

def eta_to_theta(eta: torch.Tensor):
    eta_clamped = torch.clamp(eta, -1.0, 1.0)
    return torch.arccos(eta_clamped)

def fourier_projection_A(Gamma_fn, N_modes: int, N_quad: int = 1024):
    eps = 1e-6
    theta = torch.linspace(eps, math.pi - eps, N_quad, device=device).reshape(-1, 1)
    eta = torch.cos(theta)
    with torch.set_grad_enabled(True):
        Gamma_eta = Gamma_fn(eta)
        Gamma_theta = Gamma_eta
    B = torch.sin(theta * torch.arange(1, N_modes+1, device=device).reshape(1, -1))
    lam = 1e-10
    BtB = B.T @ B + lam * torch.eye(N_modes, device=device)
    BtG = B.T @ Gamma_theta
    A = torch.linalg.solve(BtB, BtG) / (2.0 * b * U_inf)
    return A.squeeze(1), theta.squeeze(1), Gamma_theta.squeeze(1)

def induced_coeffs_from_A(A: torch.Tensor, AR: float):
    n = torch.arange(1, A.shape[0]+1, device=A.device, dtype=A.dtype)
    CL_hat = math.pi * AR * A[0]
    CDi_hat = math.pi * AR * torch.sum(n * (A**2))
    return CL_hat, CDi_hat

def make_collocation(Nc: int = 256, strategy: str = "chebyshev"):
    if strategy == "uniform":
        eta = torch.linspace(-1.0, 1.0, Nc, device=device).reshape(-1, 1)
    elif strategy == "chebyshev":
        k = torch.arange(1, Nc+1, device=device)
        eta = torch.cos((2*k - 1) * math.pi / (2*Nc)).reshape(-1, 1)
    else:
        raise ValueError("Unknown strategy")
    return eta.requires_grad_(True)

def analytic_gamma(eta_np: np.ndarray):
    return Gamma0 * np.sqrt(np.clip(1.0 - eta_np**2, 0.0, None))

def loss_lift_consistency(Gamma_fn, CL_target, S, b, rho, U_inf, N_int=1024):
    eta = torch.linspace(-1.0, 1.0, N_int, device=device).reshape(-1, 1)
    Gamma = Gamma_fn(eta)
    dy_deta = b / 2.0
    L_hat = rho * U_inf * torch.trapz(Gamma.squeeze(1), eta.squeeze(1)) * dy_deta
    q_inf_t = 0.5 * rho * U_inf**2
    CL_hat = L_hat / (q_inf_t * S)
    return (CL_hat - CL_target)**2, CL_hat.detach()

def loss_elliptic_optimality(Gamma_fn, N_modes=9):
    A, _, _ = fourier_projection_A(Gamma_fn, N_modes=N_modes)
    n = torch.arange(1, N_modes+1, device=device, dtype=A.dtype)
    penalty = torch.sum(n[1:] * (A[1:]**2))
    return penalty, A.detach()

def loss_downwash_uniformity(Gamma_fn, N_modes=9):
    A, theta, _ = fourier_projection_A(Gamma_fn, N_modes=N_modes)
    n = torch.arange(1, N_modes+1, device=device, dtype=A.dtype).reshape(1, -1)
    B = torch.sin(theta.reshape(-1, 1) * torch.arange(1, N_modes+1, device=device).reshape(1, -1))
    numer = (B * (n * A.reshape(1, -1))).sum(dim=1)
    denom = torch.sin(theta)
    alpha_i = numer / denom
    return torch.var(alpha_i), alpha_i.detach()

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
    eta_col = make_collocation(Nc, "chebyshev")
    history = {
        "loss": [], "lift": [], "modes": [], "downwash": [], "CL_hat": [], "CDi_hat": []
    }
    for ep in range(1, epochs+1):
        opt.zero_grad()
        Gamma_fn = lambda e: model(e)
        L_lift, CL_hat = loss_lift_consistency(Gamma_fn, CL_target, S, b, rho, U_inf)
        L_modes, A_det = loss_elliptic_optimality(Gamma_fn, N_modes=N_modes)
        L_dw, _ = loss_downwash_uniformity(Gamma_fn, N_modes=N_modes) if lambda_downwash > 0 else (torch.tensor(0.0, device=device), None)
        loss = lambda_lift * L_lift + lambda_modes * L_modes + lambda_downwash * L_dw
        loss.backward()
        opt.step()
        with torch.no_grad():
            A_now, _, _ = fourier_projection_A(Gamma_fn, N_modes=N_modes)
            CL_proj, CDi_proj = induced_coeffs_from_A(A_now, AR)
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
    eta_np = np.linspace(-1, 1, 400)
    eta_t = torch.from_numpy(eta_np).float().to(device).reshape(-1, 1)
    with torch.no_grad():
        Gamma_pred = model(eta_t).cpu().numpy().squeeze()
    Gamma_ana = analytic_gamma(eta_np)
    Gamma_fn = lambda e: model(e)
    A, _, _ = fourier_projection_A(Gamma_fn, N_modes=15)
    CL_hat, CDi_hat = induced_coeffs_from_A(A, AR)
    CDi_theory = CL_target**2 / (math.pi * AR)
    print("\n---- Evaluation ----")
    print(f"CL (proj)      = {CL_hat.item():.6f} | target = {CL_target:.6f}")
    print(f"CDi (proj)     = {CDi_hat.item():.6f} | theory (elliptic) = {CDi_theory:.6f}")
    plt.figure(figsize=(7,5))
    plt.plot(eta_np, Gamma_ana, label="Analytic Γ(η) (elliptic)")
    plt.plot(eta_np, Gamma_pred, '--', label="PINN Γ(η)")
    plt.xlabel("η = 2y/b")
    plt.ylabel("Γ(η) [m^2/s]")
    plt.title("Spanwise Circulation")
    plt.legend()
    plt.grid(True)
    plt.show()

def check_residuals(model, N_modes=9, N_test=200):
    theta = torch.linspace(1e-3, math.pi-1e-3, N_test, device=device).reshape(-1,1)
    eta = torch.cos(theta)
    with torch.no_grad():
        Gamma = model(eta)
    A, _, _ = fourier_projection_A(lambda e: model(e), N_modes=N_modes)
    B = torch.sin(theta * torch.arange(1, N_modes+1, device=device).reshape(1,-1))
    Gamma_recon = 2*b*U_inf * (B @ A.reshape(-1,1))
    residuals = Gamma - Gamma_recon
    max_res = torch.max(torch.abs(residuals)).item()
    mean_res = torch.mean(torch.abs(residuals)).item()
    print(f"Residual check: mean = {mean_res:.3e}, max = {max_res:.3e}")
    return residuals.detach().cpu().numpy(), theta.detach().cpu().numpy()

if __name__ == "__main__":
    model, history = train_pinn(
        epochs=10000,
        lr=1e-3,
        Nc=256,
        lambda_lift=1.0,
        lambda_modes=5e-3,
        lambda_downwash=0.0,
        N_modes=11,
        print_every=300
    )
    evaluate_and_plot(model)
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
    residuals, theta = check_residuals(model, N_modes=11, N_test=300)
    plt.figure(figsize=(6,4))
    plt.plot(theta, residuals, '.-')
    plt.xlabel("θ [rad]")
    plt.ylabel("Residual Γ difference")
    plt.title("Prandtl Equation Residuals")
    plt.grid(True)
    plt.show()
