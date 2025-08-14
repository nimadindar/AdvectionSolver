import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.animation import FuncAnimation
from abc import ABC, abstractmethod


class BaseAdvectionSimulation(ABC):
    """Abstract base for advection simulations."""

    def __init__(self, nx=100, ny=100, dt=0.05, total_time=10,
                 x_range=(-5, 5), y_range=(-5, 5)):
        self.nx = nx
        self.ny = ny
        self.dt = dt
        self.total_time = total_time
        self.time_steps = int(total_time / dt)
        self.x_range = x_range
        self.y_range = y_range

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

    @abstractmethod
    def advect_step(self):
        """Perform one advection step."""
        pass

    @abstractmethod
    def event_sampling(self):
        """Return events mask from current distribution."""
        pass

    def run_simulation(self):
        """Run the simulation."""
        self.history.clear()
        self.events_history.clear()
        self.reset_distribution()

        for _ in range(self.time_steps):
            self.history.append(self.distribution.copy())
            events = self.event_sampling()
            self.events_history.append(events)
            self.advect_step()

    def create_animation(self, save_gif=False, filename='advection.gif'):
        """Animate the simulation."""
        self.run_simulation()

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
            ax.scatter(self.X[events], self.Y[events],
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
