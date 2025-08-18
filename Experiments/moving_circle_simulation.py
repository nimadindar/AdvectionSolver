
from AdvectionBase.advection_base import BaseAdvectionSimulation

import numpy as np


class CircularAdvectionSimulation(BaseAdvectionSimulation):
    def __init__(self, *args, radius=1.0, center=(0.0, 0.0), intensity=1.0, proposal_sampler_func = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.radius = radius
        self.center = center
        self.intensity = intensity  
        self.proposal_sampler_func = proposal_sampler_func or self.default_proposal_sampler

        self.u = np.ones((self.ny, self.nx)) * 0.5
        self.v = np.zeros((self.ny, self.nx))

    def reset_distribution(self):
        """Initial distribution: circle."""
        Xc, Yc = self.center
        distance = np.sqrt((self.X - Xc)**2 + (self.Y - Yc)**2)
        self.distribution = (distance <= self.radius).astype(float)

    def event_sampling(self, t):
        n_candidates = np.random.poisson(self.intensity * 50)
        cand_xy = self.proposal_sampler(n_candidates)
        if cand_xy.size == 0:
            return np.empty((0,2))

        Xc, Yc = self.center_traj(t)
        dx, dy = cand_xy[:,0] - Xc, cand_xy[:,1] - Yc
        inside = dx*dx + dy*dy <= self.radius**2
        return cand_xy[inside] 
    
    def run_simulation(self):
        """Override to use subclass event_sampling instead of base rejection_sampling."""
        self.history.clear()
        self.events_history.clear()
        self.reset_distribution()

        for _ in range(self.time_steps):
            self.history.append(self.distribution.copy())
            points = self.event_sampling()
            self.events_history.append(points)
            self.advect_step()

    def intensity_fn(self, x, y, t):
        Xc, Yc = self.center_traj(t)  
        return self.intensity * ((x - Xc)**2 + (y - Yc)**2 <= self.radius**2).astype(float)

    
    def default_proposal_sampler(self, n):
            return np.column_stack([
                np.random.uniform(self.x_range[0], self.x_range[1], n),
                np.random.uniform(self.y_range[0], self.y_range[1], n)
            ])
    
    def proposal_sampler(self, n):
        return self.proposal_sampler_func(n)
    
    def center_traj(self, t):
        """Trajectory of the CIRCULAR center along x as a function of time t."""

        return self.x_range[0] + (self.x_range[1] - self.x_range[0]) * t / self.total_time, self.center[1]