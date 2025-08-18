import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.animation import FuncAnimation
from scipy.interpolate import RegularGridInterpolator

from abc import ABC, abstractmethod


class BaseAdvectionSimulation(ABC):
    """Abstract base for advection simulations."""

    def __init__(self, nx=100, ny=100, dt=0.05, total_time=10,
                 x_range=(-5, 5), y_range=(-5, 5), method='FTCS'):
        self.nx = nx
        self.ny = ny
        self.dt = dt
        self.total_time = total_time
        self.time_steps = int(total_time / dt)
        self.x_range = x_range
        self.y_range = y_range
        self.method = method

        self.x = np.linspace(x_range[0], x_range[1], nx)
        self.y = np.linspace(y_range[0], y_range[1], ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)

        self.distribution = None
        self.u = None
        self.v = None

        self.history = []
        self.events_history = []

    @abstractmethod
    def reset_distribution(self):
        """Reset distribution for the simulation."""
        pass

    def advect_step(self):
        method_map = {
            'finite_volume': self._finite_volume_step,
            'ftcs': self._ftcs_step,
            'lax_friedrichs': self._lax_friedrichs_step,
            'semi_lagrangian': self._semi_lagrangian_step,
            'upwind': self._upwind_step
        }
        if self.method not in method_map:
            raise ValueError(f"Unknown advection method: {self.method}")
        method_map[self.method]()

    def rejection_sampling(self, intensity_fn, proposal_sampler, n_candidates=None):
        """Generalized rejection sampling."""

        if n_candidates is None:
            n_candidates = np.random.poisson(1.0)   

        if n_candidates == 0:
            return np.empty((0, 2))

        cand_xy = proposal_sampler(n_candidates)  

        x, y = cand_xy[:,0], cand_xy[:,1]
        accept_prob = intensity_fn(x, y)

        random_numbers = np.random.random(size=n_candidates)
        accepted_mask = random_numbers < accept_prob
        accepted = cand_xy[accepted_mask]

        return accepted

    def _finite_volume_step(self):
        """Perform a finite volume step for advection."""
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]
        dt = self.dt

        g = self.distribution
        u = self.u
        v = self.v

        g_right = np.roll(g, -1, axis=1)
        g_left = np.roll(g, 1, axis=1)
        flux_x = np.zeros_like(g)

        flux_x[u > 0] = u[u > 0] * g[u > 0]                
        flux_x[u <= 0] = u[u <= 0] * g_right[u <= 0]      

        flux_x_diff = flux_x - np.roll(flux_x, 1, axis=1)

        g_up = np.roll(g, -1, axis=0)
        g_down = np.roll(g, 1, axis=0)
        flux_y = np.zeros_like(g)

        flux_y[v > 0] = v[v > 0] * g[v > 0]                
        flux_y[v <= 0] = v[v <= 0] * g_up[v <= 0]          

        flux_y_diff = flux_y - np.roll(flux_y, 1, axis=0)

        self.distribution = g - (dt / dx) * flux_x_diff - (dt / dy) * flux_y_diff

        self.distribution = np.maximum(self.distribution, 0)

    def _ftcs_step(self):
        """Perform a Forward Time Centered Space (FTCS) step for advection."""
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        dgdx = np.zeros_like(self.distribution)
        dgdy = np.zeros_like(self.distribution)

        dgdx[:, 1:-1] = (self.distribution[:, 2:] - self.distribution[:, :-2]) / (2 * dx)
        dgdy[1:-1, :] = (self.distribution[2:, :] - self.distribution[:-2, :]) / (2 * dy)

        dgdx[:, 0] = (self.distribution[:, 1] - self.distribution[:, 0]) / dx
        dgdx[:, -1] = (self.distribution[:, -1] - self.distribution[:, -2]) / dx
        dgdy[0, :] = (self.distribution[1, :] - self.distribution[0, :]) / dy
        dgdy[-1, :] = (self.distribution[-1, :] - self.distribution[-2, :]) / dy

        dgdt = -(self.u * dgdx + self.v * dgdy)

        self.distribution += self.dt * dgdt

        self.distribution = np.maximum(self.distribution, 0)

    def _lax_friedrichs_step(self):
        """Perform a Lax-Friedrichs step for advection."""
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        g_right = np.roll(self.distribution, -1, axis=1) 
        g_left = np.roll(self.distribution, 1, axis=1)   
        g_up = np.roll(self.distribution, -1, axis=0)    
        g_down = np.roll(self.distribution, 1, axis=0)  

        g_avg = 0.25 * (g_right + g_left + g_up + g_down)

        dgdx = (g_right - g_left) / (2 * dx)
        dgdy = (g_up - g_down) / (2 * dy)

        advection_term = -(self.u * dgdx + self.v * dgdy)

        self.distribution = g_avg + self.dt * advection_term

        self.distribution = np.maximum(self.distribution, 0)
    
    def _semi_lagrangian_step(self):
        """Perform a semi-Lagrangian step for advection."""
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        X, Y = np.meshgrid(self.x, self.y, indexing='xy')

        X_dep = X - self.u * self.dt
        Y_dep = Y - self.v * self.dt

        X_dep = np.mod(X_dep - self.x[0], self.x[-1] - self.x[0]) + self.x[0]
        Y_dep = np.mod(Y_dep - self.y[0], self.y[-1] - self.y[0]) + self.y[0]

        interp = RegularGridInterpolator((self.y, self.x), self.distribution, bounds_error=False, fill_value=0)

        departure_points = np.stack([Y_dep.ravel(), X_dep.ravel()], axis=-1)

        g_new = interp(departure_points).reshape(self.ny, self.nx)

        self.distribution = np.maximum(g_new, 0)  

    def _upwind_step(self):
        """Perform an upwind step for advection."""
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        dgdx = np.zeros_like(self.distribution)
        dgdy = np.zeros_like(self.distribution)

        u_positive = self.u > 0
        u_negative = self.u < 0
        dgdx[u_positive] = (self.distribution[u_positive] - np.roll(self.distribution, 1, axis=1)[u_positive]) / dx
        dgdx[u_negative] = (np.roll(self.distribution, -1, axis=1)[u_negative] - self.distribution[u_negative]) / dx

        v_positive = self.v > 0
        v_negative = self.v < 0
        dgdy[v_positive] = (self.distribution[v_positive] - np.roll(self.distribution, 1, axis=0)[v_positive]) / dy
        dgdy[v_negative] = (np.roll(self.distribution, -1, axis=0)[v_negative] - self.distribution[v_negative]) / dy

        dgdt = -(self.u * dgdx + self.v * dgdy)

        self.distribution += self.dt * dgdt

        self.distribution = np.maximum(self.distribution, 0)

        self.distribution = np.clip(self.distribution, 0, 1)

    def run_simulation(self):
        """Run the simulation."""
        self.history.clear()
        self.events_history.clear()
        self.reset_distribution()

        for _ in range(self.time_steps):
            self.history.append(self.distribution.copy())
            mask = self.rejection_sampling()
            self.events_history.append(mask)
            self.advect_step()

    def create_animation(self, save_gif=False, filename='advection.gif'):
        """Animate the simulation."""
        if not self.history:  
            raise RuntimeError("Simulation has not been run. Call run_simulation() first.")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.patch.set_facecolor('black')
        ax.set_facecolor('black')

        colors = ['#000011', '#001155', '#0033aa', '#0066ff',
                  '#3399ff', '#66ccff', '#99ffff']
        cmap = LinearSegmentedColormap.from_list('advection', colors, N=256)

        im = ax.imshow(self.history[0],
                       extent=[self.x_range[0], self.x_range[1],
                               self.y_range[0], self.y_range[1]],
                       cmap=cmap, aspect='auto', origin='lower',
                       vmin=0, vmax=1)
        ax.set_aspect('equal', adjustable='box')

        if self.u is not None and self.v is not None:
            skip = 8
            ax.quiver(self.X[::skip, ::skip], self.Y[::skip, ::skip],
                      self.u[::skip, ::skip], self.v[::skip, ::skip],
                      color='white', alpha=0.6, scale=10, width=0.003)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Distribution Amplitude', color='white', fontsize=12)
        cbar.ax.yaxis.set_tick_params(color='white')
        cbar.ax.tick_params(labelcolor='white')

        ax.set_xlabel('X Position', color='white', fontsize=12)
        ax.set_ylabel('Y Position', color='white', fontsize=12)
        ax.set_title('Advection Simulation', color='white', fontsize=14)
        ax.tick_params(colors='white')

        time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                            color='white', fontsize=12, verticalalignment='top')

        def animate(frame):
            im.set_array(self.history[frame])
            time_text.set_text(f'Time: {frame * self.dt:.1f}s')
            events = self.events_history[frame]
            if events.size: 
                ax.scatter(events[:, 0], events[:, 1],
                        color='red', s=1, alpha=0.5)
            return [im, time_text]

        anim = FuncAnimation(fig, animate,
                             frames=len(self.history),
                             interval=50, blit=True, repeat=True)

        if save_gif:
            print(f"Saving animation as {filename}...")
            anim.save(filename, writer='pillow', fps=20, dpi=80)
            print("Animation saved!")

        plt.tight_layout()
        plt.show()
        return anim

    def save_events_to_csv(self, events, filename="events.csv"):
        """Save sampled events to a CSV file."""
        if not events:
            print("No events to save.")
            return

        all_events = np.concatenate(events, axis=0)

        df = pd.DataFrame(all_events, columns=["x", "y", "t"])

        df.to_csv(filename, index=False)
        print(f"Saved {len(df)} events → {filename}")