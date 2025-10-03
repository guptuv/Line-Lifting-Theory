import numpy as np
import matplotlib.pyplot as plt

# Wing parameters
b = 10.0       # span (m)
S = 20.0       # area (m^2)
taper_ratio = 1/3  # tip/root chord ratio

# Compute root and tip chords from geometry
c_root = 2*S / (b*(1+taper_ratio))
c_tip = taper_ratio * c_root


# Span stations
y = np.array([-b/2, b/2])
chords = np.array([c_tip, c_tip])  # at tips
chords_mid = np.array([c_root, c_root])  # at root (centerline)

# Planform outline (top view) coordinates
# Root leading/trailing edge
x_root_le = 0
x_root_te = c_root
# Tip leading/trailing edge (assume no sweep for now)
x_tip_le = 0
x_tip_te = c_tip

# Outline polygon (clockwise)
X_outline = [x_root_le, x_tip_le, x_tip_te, x_root_te, x_root_le]
Y_outline = [0, b/2, b/2, 0, 0]
X_outline2 = [x_root_le, x_tip_le, x_tip_te, x_root_te, x_root_le]
Y_outline2 = [0, -b/2, -b/2, 0, 0]

# Airfoil generator (NACA 4-digit, here 0012)
def naca4(code="0012", n=100):
    m = int(code[0])/100.0
    p = int(code[1])/10.0
    t = int(code[2:])/100.0
    x = np.linspace(0,1,n)
    yt = 5*t*(0.2969*np.sqrt(x)-0.1260*x-0.3516*x**2+0.2843*x**3-0.1015*x**4)
    if m == 0 and p == 0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        yc = np.where(x<p, m/p**2*(2*p*x-x**2), m/(1-p)**2*((1-2*p)+2*p*x-x**2))
        dyc_dx = np.where(x<p, 2*m/p**2*(p-x), 2*m/(1-p)**2*(p-x))
    theta = np.arctan(dyc_dx)
    xu = x - yt*np.sin(theta)
    xl = x + yt*np.sin(theta)
    yu = yc + yt*np.cos(theta)
    yl = yc - yt*np.cos(theta)
    X = np.concatenate([xu[::-1], xl[1:]])
    Y = np.concatenate([yu[::-1], yl[1:]])
    return X, Y

# Generate airfoil shape
X_af, Y_af = naca4("2412", n=200)

# Scale to root and tip chord
X_root = X_af * c_root
Y_root = Y_af * c_root * 0.12  # just scaling thickness visually

X_tip = X_af * c_tip
Y_tip = Y_af * c_tip * 0.12

# Plotting
fig, axs = plt.subplots(1,2, figsize=(12,5))

# Top view
axs[0].plot(X_outline, Y_outline, 'b-')
axs[0].plot(X_outline2, Y_outline2, 'b-')
axs[0].set_aspect('equal')
axs[0].set_title("Wing Planform (Top View)")
axs[0].set_xlabel("x (chord) [m]")
axs[0].set_ylabel("y (span) [m]")
axs[0].grid(True)

# Cross-sections at root and tip
axs[1].plot(X_root, Y_root, 'r-', label=f"Root airfoil (c={c_root:.2f} m)")
axs[1].plot(X_tip, Y_tip+0.15, 'g-', label=f"Tip airfoil (c={c_tip:.2f} m, shifted)")
axs[1].set_aspect('equal')
axs[1].set_title("Airfoil Cross-Sections")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()
