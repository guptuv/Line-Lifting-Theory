import numpy as np
import matplotlib.pyplot as plt


a = 110
length = 50  
time = 4     
nodes = 500  

dx = length / (nodes - 1)
dy = length / (nodes - 1)

dt = min(dx**2 / (4 * a), dy**2 / (4 * a))
t_nodes = int(time / dt) + 1

u = np.zeros((nodes, nodes), dtype=np.float32) + 20.0

u[0, :]  = np.linspace(0, 100, nodes, dtype=np.float32)
u[-1, :] = np.linspace(0, 100, nodes, dtype=np.float32)
u[:, 0]  = np.linspace(0, 100, nodes, dtype=np.float32)
u[:, -1] = np.linspace(0, 100, nodes, dtype=np.float32)

w = np.empty_like(u)

fig, axis = plt.subplots()
img = axis.imshow(u, cmap="jet", vmin=0, vmax=100, origin="lower")
plt.colorbar(img, ax=axis)

for step in range(t_nodes):
  
    w[:] = u

   
    dd_ux = (w[:-2, 1:-1] - 2 * w[1:-1, 1:-1] + w[2:, 1:-1]) / dx**2
    dd_uy = (w[1:-1, :-2] - 2 * w[1:-1, 1:-1] + w[1:-1, 2:]) / dy**2

    u[1:-1, 1:-1] = w[1:-1, 1:-1] + dt * a * (dd_ux + dd_uy)

    
    if step % 50 == 0:
        counter = step * dt
        avg_temp = float(np.mean(u))  
        print(f"t: {counter:.3f} [s], Average temperature: {avg_temp:.2f} °C")
        img.set_data(u)
        axis.set_title(f"Distribution at t={counter:.3f} s")
        plt.pause(0.01)

plt.show()
