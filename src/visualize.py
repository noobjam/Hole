
"""
Visualization module.

Helper functions for plotting ray trajectories and debug visualizations using Matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def plot_trajectory_2d(trajectory, M=1.0, title="Black Hole Ray Tracing"):
    """
    Plots the trajectory in the equatorial plane (assuming theta=pi/2 approx).
    
    Args:
        trajectory: Array of shape (N, 8) from integrator.
        M: Mass of black hole.
        title: Plot title.
    """
    # Extract r and phi
    r = trajectory[:, 1]
    phi = trajectory[:, 3]
    
    # Convert to Cartesian for plotting
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot Black Hole (Event Horizon)
    bh = Circle((0, 0), 2*M, color='black', label=f'Horizon ($2M$)')
    ax.add_patch(bh)
    
    # Plot Photon Sphere (unstable orbit)
    # photon_sphere = Circle((0, 0), 3*M, color='red', fill=False, linestyle='--', label=f'Photon Sphere ($3M$)')
    # ax.add_patch(photon_sphere)
    
    # Plot Trajectory
    ax.plot(x, y, label='Light Ray')
    
    # Plot start point
    ax.plot(x[0], y[0], 'go', label='Start')
    
    ax.set_aspect('equal')
    ax.set_xlabel('x [M]')
    ax.set_ylabel('y [M]')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Set limits based on trajectory, but ensure we see the BH
    max_range = max(np.max(np.abs(x)), np.max(np.abs(y)), 4*M)
    ax.set_xlim(-max_range*1.1, max_range*1.1)
    ax.set_ylim(-max_range*1.1, max_range*1.1)
    
    plt.savefig('trajectory.png')
    print("Saved plot to trajectory.png")
    # plt.show()

