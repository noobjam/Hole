
"""
Camera module for the Black Hole Ray Tracer.

This module defines the camera system, which generates the initial conditions (position and momentum)
for light rays corresponding to each pixel in the image plane. It supports arbitrary camera positioning
and orientation in spherical coordinates.

It also includes a CinematicPath class for defining keyframe-based camera movements.
"""

import numpy as np

class Camera:
    """
    Virtual camera for the ray tracer.
    
    Responsible for generating the initial 8-vector state (t, r, theta, phi, pt, pr, ptheta, pphi)
    for every pixel in the screen.
    
    Attributes:
        resolution (tuple): (width, height) of the image.
        width (int): Image width.
        height (int): Image height.
        M (float): Mass of the black hole.
        fov (float): Field of View in degrees.
        pos_sph (np.ndarray): Position in spherical coordinates (r, theta, phi).
        pos_cart (np.ndarray): Position in Cartesian coordinates.
        forward (np.ndarray): Forward direction vector (normalized).
        right (np.ndarray): Right direction vector (normalized).
        up (np.ndarray): Up direction vector (normalized).
        screen_width (float): Physical width of the virtual screen plane.
        screen_height (float): Physical height of the virtual screen plane.
    """
    def __init__(self, position, look_at, up=None, fov=60.0, resolution=(800, 600), M=1.0):
        """
        Initializes the Camera.

        Args:
            position (tuple): Camera position (r, theta, phi) in spherical coordinates.
            look_at (tuple): Target point to look at in Cartesian coordinates (usually (0,0,0)).
            up (tuple, optional): Up vector. Defaults to Z-up, or Y-up if looking down Z.
            fov (float): Vertical Field of View in degrees.
            resolution (tuple): (width, height) in pixels.
            M (float): Mass of the black hole (scales the world).
        """
        self.resolution = resolution
        self.width, self.height = resolution
        self.M = M
        self.fov = fov
        
        self.pos_sph = np.array(position, dtype=np.float64) 
        self.pos_cart = self.spherical_to_cartesian(self.pos_sph[0], self.pos_sph[1], self.pos_sph[2])
        
        target = np.array(look_at, dtype=np.float64)
        
        forward = target - self.pos_cart
        norm = np.linalg.norm(forward)
        if norm < 1e-9:
            forward = np.array([1.0, 0, 0])
        else:
            forward = forward / norm
        
        # World Up
        world_up = np.array([0., 0., 1.])
        if np.abs(np.dot(forward, world_up)) > 0.99:
            world_up = np.array([0., 1., 0.])
            
        right = np.cross(forward, world_up)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-9:
             right = np.array([1.0, 0, 0])
        else:
             right = right / right_norm
        
        up_vec = np.cross(right, forward)
        
        self.forward = forward
        self.right = right
        self.up = up_vec
        
        # Screen Setup
        aspect = self.width / self.height
        alpha = np.radians(fov / 2.0)
        self.screen_height = 2.0 * np.tan(alpha)
        self.screen_width = self.screen_height * aspect
        
    def spherical_to_cartesian(self, r, theta, phi):
        """
        Converts spherical coordinates to Cartesian.
        """
        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)
        return np.array([x, y, z])
        
    def generate_rays(self):
        """
        Generates the initial state vectors for all pixels.

        This involves:
        1. Creating a grid of points on the virtual screen plane.
        2. Calculating the ray direction in Cartesian space for each pixel.
        3. Converting this Cartesian direction into the canonical momenta (p_r, p_theta, p_phi) corresponding
           to a locally Minkowskian frame at the camera's location, and then transforming them
           to the global coordinate basis.
        
        Returns:
            np.ndarray: Array of shape (N, 8) containing the initial state for each ray.
                        State = [t, r, theta, phi, pt, pr, ptheta, pphi]
        """
        X = np.linspace(-self.screen_width/2, self.screen_width/2, self.width)
        Y = np.linspace(self.screen_height/2, -self.screen_height/2, self.height)
        
        grid_x, grid_y = np.meshgrid(X, Y)
        grid_x = grid_x.flatten()
        grid_y = grid_y.flatten()
        N = len(grid_x)
        
        ray_dirs_cart = (self.forward[None, :] + 
                         grid_x[:, None] * self.right[None, :] + 
                         grid_y[:, None] * self.up[None, :])
                         
        norms = np.linalg.norm(ray_dirs_cart, axis=1)
        ray_dirs_cart /= norms[:, None]
        
        # Rays to Spherical Momenta
        r_c, th_c, ph_c = self.pos_sph
        sin_th = np.sin(th_c)
        cos_th = np.cos(th_c)
        sin_ph = np.sin(ph_c)
        cos_ph = np.cos(ph_c)
        
        e_r = np.array([sin_th*cos_ph, sin_th*sin_ph, cos_th])
        e_th = np.array([cos_th*cos_ph, cos_th*sin_ph, -sin_th])
        e_ph = np.array([-sin_ph, cos_ph, 0.0])
        
        p1 = np.sum(ray_dirs_cart * e_r[None, :], axis=1) # r
        p2 = np.sum(ray_dirs_cart * e_th[None, :], axis=1) # th
        p3 = np.sum(ray_dirs_cart * e_ph[None, :], axis=1) # ph
        
        f = 1.0 - 2.0*self.M / r_c
        
        # Assuming r_c > 2M
        # If camera is inside horizon or very close, f < 0.
        # But for cinematic path, we stay outside.
        if f <= 0:
             f = 1e-4 # Hack to prevent crash if camera clips horizon
        
        sqrt_f = np.sqrt(f)
        
        # Canonical Momenta
        p_t = -1.0 * sqrt_f
        p_r = p1 / sqrt_f
        p_theta = r_c * p2
        p_phi = r_c * sin_th * p3
        
        zeros = np.zeros(N)
        ones = np.ones(N)
        
        states = np.stack([
            zeros, # t
            ones * r_c,
            ones * th_c,
            ones * ph_c,
            ones * p_t,
            p_r,
            p_theta,
            p_phi
        ], axis=1)
        
        return states

class CinematicPath:
    """
    Manages a sequence of camera keyframes for cinematic rendering.
    
    interpolates position and FoV over time.
    """
    def __init__(self, M):
        self.M = M
        self.keyframes = []
        
    def add_keyframe(self, t, r, theta, phi, look_at=(0,0,0), fov=50.0):
        """Adds a keyframe at time t."""
        self.keyframes.append({
            't': t,
            'pos': (r, theta, phi),
            'look': look_at,
            'fov': fov
        })
        
    def get_camera(self, t, width, height):
        """
        Returns a Camera instance interpolated at time t.
        
        Args:
            t (float): Current time/frame index.
            width (int): Screen width.
            height (int): Screen height.
            
        Returns:
            Camera: Interpolated camera.
        """
        # Find keyframes
        # Linear interpolation
        if not self.keyframes:
            return None
            
        kf_prev = self.keyframes[0]
        kf_next = self.keyframes[-1]
        
        for kf in self.keyframes:
            if kf['t'] > t:
                 kf_next = kf
                 break
            kf_prev = kf
            
        if kf_prev['t'] == kf_next['t']:
            alpha = 0
        else:
            alpha = (t - kf_prev['t']) / (kf_next['t'] - kf_prev['t'])
            alpha = np.clip(alpha, 0.0, 1.0)
            
        # Interpolate Pos (Spherical)
        r = kf_prev['pos'][0] * (1-alpha) + kf_next['pos'][0] * alpha
        th = kf_prev['pos'][1] * (1-alpha) + kf_next['pos'][1] * alpha
        ph = kf_prev['pos'][2] * (1-alpha) + kf_next['pos'][2] * alpha
        
        # Interpolate FOV
        fov = kf_prev.get('fov', 50.0) * (1-alpha) + kf_next.get('fov', 50.0) * alpha
        
        cam = Camera(
            position=(r, th, ph),
            look_at=(0,0,0), 
            resolution=(width, height),
            M=self.M,
            fov=fov 
        )
        return cam
