
"""
Skybox module.

Handles the generation and sampling of the celestial background (skybox).
Supports procedural grid generation to visualize spatial curvature.
"""

import numpy as np

class Skybox:
    """
    Represents a spherical background environment.
    
    Attributes:
        grid_color (np.ndarray): Color of the grid lines.
        bg_color (np.ndarray): Base background color.
        grid_scale (float): Scale factor for the grid pattern frequency.
    """
    def __init__(self, grid_color=(0.0, 0.8, 1.0), bg_color=(0.0, 0.01, 0.02), grid_scale=20.0):
        """
        Initializes the Skybox.

        Args:
            grid_color (tuple): RGB color for the grid.
            bg_color (tuple): RGB color for the void background.
            grid_scale (float): Frequency of grid lines.
        """
        self.grid_color = np.array(grid_color)
        self.bg_color = np.array(bg_color)
        self.grid_scale = grid_scale
        
    def sample(self, theta, phi):
        """
        Samples the skybox color at spherical coordinates (theta, phi).
        
        This generates a procedural grid pattern with faint stars to assist in visualising
        gravitational lensing effects.
        
        Args:
           theta (np.ndarray): Polar angle [0, pi].
           phi (np.ndarray): Azimuthal angle [0, 2pi].
           
        Returns:
            np.ndarray: Array of shape (N, 3) containing RGB colors.
        """
        # Grid Pattern
        # Map theta, phi to u, v in [0, 1]
        u = (phi % (2*np.pi)) / (2*np.pi)
        v = theta / np.pi
        
        # Checkerboard / Grid Logic
        u_scaled = u * self.grid_scale
        v_scaled = v * (self.grid_scale / 2.0)
        
        # Grid Lines thickness
        thickness = 0.03 # Thinner, sharper lines
        
        # Fractional part
        uf = u_scaled - np.floor(u_scaled)
        vf = v_scaled - np.floor(v_scaled)
        
        # Lines at edges 0.0 and 1.0
        is_grid_u = (uf < thickness) | (uf > 1.0 - thickness)
        is_grid_v = (vf < thickness) | (vf > 1.0 - thickness)
        
        is_grid = is_grid_u | is_grid_v
        
        # Colors
        colors = np.zeros((len(theta), 3))
        
        # Adding faint stars to background
        # Simple hash for star noise
        noise = (np.sin(phi * 80.0) * np.cos(theta * 80.0)) > 0.99
        colors[:, 0] += noise * 0.8
        colors[:, 1] += noise * 0.8
        colors[:, 2] += noise * 0.9
        
        # Add Grid (Cyan/Electric Blue)
        grid_indices = np.where(is_grid)[0]
        if len(grid_indices) > 0:
            colors[grid_indices] = self.grid_color * 1.5 # Glow
            
        return colors

