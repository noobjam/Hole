"""
Renderer module for visualizing the black hole.

This module is responsible for the ray tracing loop, impact parameter culling,
integration of geodesics, and applying visual effects such as the accretion disk,
Doppler beaming, gravitational redshift, and skybox rendering.
"""

import numpy as np
import time
from src.integrator import step_rk4
from src.physics import get_derivatives_kerr_vectorized
from src.skybox import Skybox

class Renderer:
    """
    Handles the backward ray tracing and rendering pipeline.
    
    Attributes:
        camera (Camera): The camera object defining the view.
        M (float): Mass of the black hole.
        a (float): Spin parameter of the black hole.
        disk_inner (float): Inner radius of the accretion disk.
        disk_outer (float): Outer radius of the accretion disk.
        skybox (Skybox): The skybox for background environment.
        noise_table (np.ndarray): Pre-generated noise for disk texture.
    """
    def __init__(self, camera, M=1.0, a=0.9, disk_inner=None, disk_outer=20.0):
        """
        Initializes the Renderer.

        Args:
            camera (Camera): Camera used for generating initial rays.
            M (float): Mass of the black hole.
            a (float): Spin parameter.
            disk_inner (float, optional): Inner disk radius. Defaults to 2.4*M (approx ISCO).
            disk_outer (float, optional): Outer disk radius. Defaults to 20.0*M.
        """
        self.camera = camera
        self.M = M
        self.a = a
        if disk_inner is None:
            self.disk_inner = 2.4 * M
        else:
            self.disk_inner = disk_inner * M
        self.disk_outer = disk_outer * M
        
        # Initialize Skybox
        self.skybox = Skybox(grid_scale=16.0)
        
        # Noise used for the accretion disk texture
        self.noise_size = 256
        self.noise_table = np.random.rand(self.noise_size, self.noise_size)

    def sample_noise(self, u, v):
        """
        Samples the noise table with simple nearest-neighbor lookup.

        Args:
            u (float/array): U coordinate [0, 1].
            v (float/array): V coordinate [0, 1].
            
        Returns:
            float/array: Noise value.
        """
        u = (u % 1.0) * self.noise_size
        v = (v % 1.0) * self.noise_size
        xi = u.astype(int)
        yi = v.astype(int)
        return self.noise_table[xi, yi]

    def render(self, steps=150, dt=1.0, time_val=0.0, skybox=None):
        """
        Executes the ray tracing render loop.

        Args:
            steps (int): Number of integration steps per ray.
            dt (float): Integration step size.
            time_val (float): Current simulation time (used for disk rotation).
            skybox (Skybox, optional): Custom skybox to use.

        Returns:
            np.ndarray: Rendered image of shape (Height, Width, 3).
        """
        state = self.camera.generate_rays()
        N = state.shape[0]
        
        # Load Skybox if not provided
        if skybox is None:
            skybox = Skybox(bg_color=(0.0, 0.0, 0.0), grid_color=(0.0, 0.8, 1.0))
        width, height = self.camera.resolution
        
        image = np.zeros((N, 3))
        active_mask = np.ones(N, dtype=bool)
        prev_theta = state[:, 2].copy()
        
        # IMPACT PARAMETER CULLING
        # Optimization: Early rejection of rays with large impact parameters (b).
        # At large distance, b^2 ~ L^2 / E^2.
        # Rays with b significantly larger than the disk outer radius will likely hit the skybox directly.
        
        E = -state[:, 4]
        current_th = state[:, 2]
        p_th = state[:, 6]
        p_ph = state[:, 7]
        
        # Approximate component of angular momentum squared (L^2)
        sin_th = np.sin(current_th)
        L_sq = p_th**2 + (p_ph / (sin_th + 1e-6))**2
        b_sq = L_sq / (E**2 + 1e-6)
        
        # Cull rays with impact parameter > 35.0 (Disk is 25.0 max usually)
        cull_mask = b_sq > (35.0 * self.M)**2
        
        # Set culled regions to invalid immediately (optimization)
        active_mask[cull_mask] = False
        
        for i in range(steps):
            if np.sum(active_mask) == 0:
                break
                
            current_active_indices = np.where(active_mask)[0]
            current_states_active = state[current_active_indices]
            
            # Run RK4 Step
            next_states_active = step_rk4(
                get_derivatives_kerr_vectorized, 
                current_states_active, 
                dt, self.M, self.a
            )
            state[current_active_indices] = next_states_active
            
            r = next_states_active[:, 1]
            theta = next_states_active[:, 2]
            
            # 1. Event Horizon Check
            # r_plus = M + sqrt(M^2 - a^2)
            r_plus = self.M + np.sqrt(self.M**2 - self.a**2)
            horizon_mask = r < 1.05 * r_plus
            hit_horizon_indices = current_active_indices[horizon_mask]
            
            # 2. Escape Check (Skybox)
            # Rays that go very far out are mapped to the skybox.
            escape_mask = r > 500.0 * self.M
            escaped_indices = current_active_indices[escape_mask]
            
            active_mask[hit_horizon_indices] = False
            active_mask[escaped_indices] = False
            
            if len(escaped_indices) > 0:
                # Sample Skybox
                esc_theta = state[escaped_indices, 2]
                esc_phi = state[escaped_indices, 3]
                
                sky_colors = skybox.sample(esc_theta, esc_phi)
                image[escaped_indices] = sky_colors
                
            # 3. Accretion Disk Check
            # Check if ray crossed the equatorial plane (theta = pi/2)
            curr_theta = theta
            prev_theta_subset = prev_theta[current_active_indices]
            pi_2 = np.pi / 2.0
            crossed = (curr_theta - pi_2) * (prev_theta_subset - pi_2) < 0
            
            if np.any(crossed):
                 local_crossed = np.where(crossed)[0]
                 global_crossed = current_active_indices[local_crossed]
                 r_cross = next_states_active[local_crossed, 1]
                 
                 # Check if crossing is within disk radii
                 disk_hit = (r_cross > self.disk_inner) & (r_cross < self.disk_outer)
                 if np.any(disk_hit):
                     hit_indices = global_crossed[disk_hit]
                     r_hits = r_cross[disk_hit]
                     
                     # --- Disk Coloring Logic ---
                     phi_hits = state[hit_indices, 3]
                     
                     # Rotational Phase for texturing
                     rot_speed = 8.0 * (self.M / (r_hits+0.1))**1.5 
                     phase = phi_hits - rot_speed * time_val
                     
                     noise = self.sample_noise(r_hits * 0.1, phase / (2*3.14))
                     
                     # Doppler Factor Calculation
                     # D = 1 / [gamma (1 - v . n)]
                     # Simplified relativistic beaming approximation using beta ~ 0.5/sqrt(r)
                     L = state[hit_indices, 7]
                     E = -state[hit_indices, 4]
                     b_phi = L/(E + 1e-9)
                     beta = 0.5 / np.sqrt(r_hits/self.M)
                     doppler = (1.0 - np.sign(b_phi)*beta)**4
                     doppler = np.clip(doppler, 0.2, 3.0)
                     
                     # Temperature Gradient (Blackbody-ish)
                     norm_r = np.clip((15.0*self.M / r_hits) - 0.2, 0.0, 1.0)
                     
                     c_inner = np.array([0.7, 0.85, 1.0]) # Blue-ish White (Hot)
                     c_mid = np.array([1.0, 0.9, 0.8])    # Yellow/White
                     c_outer = np.array([0.8, 0.1, 0.05]) # Red (Cool)
                     
                     base = np.zeros((len(r_hits), 3))
                     mask_inner = norm_r > 0.6
                     
                     # Interpolate Inner -> Mid
                     t = (norm_r[mask_inner] - 0.6) / 0.4
                     base[mask_inner] = t[:, None] * c_inner + (1-t)[:, None] * c_mid
                     
                     # Interpolate Mid -> Outer
                     mask_outer = ~mask_inner
                     t = norm_r[mask_outer] / 0.6
                     base[mask_outer] = t[:, None] * c_mid + (1-t)[:, None] * c_outer
                     
                     # Texture Contrast
                     noise = (noise - 0.2) * 2.0 + 0.2 
                     noise = np.clip(noise, 0.0, 2.0)
                     
                     # Apply Relativistic Frequency Shift (False Color)
                     # Receding (Redshift) -> Redder
                     # Approaching (Blueshift) -> Bluer
                     
                     tint = np.ones((len(doppler), 3))
                     
                     # Blue Shift for D > 1
                     mask_blue = doppler > 1.0
                     beta_blue = np.clip((doppler[mask_blue] - 1.0), 0.0, 1.0)
                     tint[mask_blue, 0] -= 0.2 * beta_blue 
                     tint[mask_blue, 1] += 0.1 * beta_blue 
                     tint[mask_blue, 2] += 0.4 * beta_blue 
                     
                     # Red Shift for D < 1
                     mask_red = doppler <= 1.0
                     beta_red = np.clip((1.0 - doppler[mask_red]), 0.0, 0.8)
                     tint[mask_red, 0] += 0.3 * beta_red 
                     tint[mask_red, 1] -= 0.2 * beta_red
                     tint[mask_red, 2] -= 0.3 * beta_red
                     
                     # Final Composition
                     final_color = base * tint * (noise + 0.1)[:, None] * doppler[:, None]
                     
                     image[hit_indices] = np.clip(final_color, 0.0, 10.0) 
                      
                     active_mask[hit_indices] = False
            
            prev_theta[current_active_indices] = state[current_active_indices, 2]
            
        return image.reshape((height, width, 3))
