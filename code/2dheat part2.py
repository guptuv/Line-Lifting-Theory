import numpy as np

import matplotlib.pyplot as plt

# Problem setup
a = 110
length = 50  # mm
time = 4     # seconds
nodes = 5000  # you can try 1000 or higher later

dx = length / (nodes - 1)
dy = length / (nodes - 1)

dt = min(dx**2 / (4 * a), dy**2 / (4 * a))
t_nodes = int(time / dt) + 1

# Initial condition
u = np.zeros((nodes, nodes)) + 20  # Plate initially at 20°C


# Boundary conditions
u[0, :]  = np.linspace(0, 100, nodes)
u[-1, :] = np.linspace(0, 100, nodes)
u[:, 0]  = np.linspace(0, 100, nodes)
u[:, -1] = np.linspace(0, 100, nodes)

# Visualization setup
fig, axis = plt.subplots()
img = axis.imshow(u, cmap="jet", vmin=0, vmax=100, origin="lower")
plt.colorbar(img, ax=axis)

# Simulation loop
for step in range(t_nodes):
    w = u.copy()

    # Vectorized finite-difference update (no loops!)
    dd_ux = (w[:-2, 1:-1] - 2*w[1:-1, 1:-1] + w[2:, 1:-1]) / dx**2
    dd_uy = (w[1:-1, :-2] - 2*w[1:-1, 1:-1] + w[1:-1, 2:]) / dy**2

    u[1:-1, 1:-1] = w[1:-1, 1:-1] + dt * a * (dd_ux + dd_uy)

    # Occasionally update plot to keep it smooth
    if step % 50 == 0:
        counter = step * dt
        print(f"t: {counter:.3f} [s], Average temperature: {np.mean(u):.2f} °C")
        img.set_data(u)
        axis.set_title(f"Distribution at t={counter:.3f} s")
        plt.pause(0.01)

plt.show()
