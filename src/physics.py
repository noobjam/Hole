"""
Physics module for General Relativistic Ray Tracing in Kerr Spacetime.

This module implements the core equations of motion for null geodesics (light rays)
immersed in the gravitational field of a rotating black hole, described by the
Kerr metric in Boyer-Lindquist coordinates.

References:
    - "Gravitation", Misner, Thorne, Wheeler.
    - "The Mathematical Theory of Black Holes", S. Chandrasekhar.
"""

import numpy as np

def get_derivatives_kerr_vectorized(state, M=1.0, a=0.9):
    """
    Calculates derivatives of the state vector for null geodesics in the Kerr metric.
    
    The state vector is 8-dimensional: [t, r, theta, phi, pt, pr, ptheta, pphi].
    The metric is assumed to be in Boyer-Lindquist coordinates.
    
    Args:
        state (np.ndarray): State vector of shape (N, 8) or (8,).
        M (float): Mass of the black hole.
        a (float): Spin parameter of the black hole (|a| < M).
    
    Returns:
        np.ndarray: Derivatives of the state vector, same shape as input.
    """
    if state.ndim == 1:
        state = state[None, :]
        was_1d = True
    else:
        was_1d = False
        
    t = state[:, 0]
    r = state[:, 1]
    theta = state[:, 2]
    phi = state[:, 3]
    pt = state[:, 4]
    pr = state[:, 5]
    ptheta = state[:, 6]
    pphi = state[:, 7]
    
    # Pre-compute common terms
    r2 = r**2
    a2 = a**2
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    sin2_theta = sin_theta**2
    cos2_theta = cos_theta**2
    
    sigma = r2 + a2 * cos2_theta
    delta = r2 - 2.0*M*r + a2
    
    inv_sigma = 1.0 / sigma
    inv_delta = 1.0 / delta
    inv_sin2 = 1.0 / sin2_theta
    
    # Inverse Metric Components g^uv
    # Calculated analytically from block matrix inversion of Kerr metric
    
    # A = (r^2 + a^2)^2 - delta * a^2 sin^2 theta
    A = (r2 + a2)**2 - delta * a2 * sin2_theta
    
    g_tt = -A * (inv_delta * inv_sigma)
    g_rr = delta * inv_sigma
    g_thth = inv_sigma
    g_phph = (delta - a2 * sin2_theta) * (inv_delta * inv_sigma * inv_sin2)
    g_tph = - (2.0*M*r*a) * (inv_delta * inv_sigma)
    
    # 1. Coordinate Derivatives dx^u/dlambda = g^uv p_v
    # dt = g^tt pt + g^tph pphi
    # dr = g^rr pr
    # dtheta = g^thth ptheta
    # dphi = g^tph pt + g^phph pphi
    
    dt = g_tt * pt + g_tph * pphi
    dr_coord = g_rr * pr
    dtheta = g_thth * ptheta
    dphi = g_tph * pt + g_phph * pphi
    
    # 2. Momentum Derivatives dp_u/dlambda = -0.5 * (d_u g^ab) p_a p_b
    dpt_new = np.zeros_like(pt) # Metric is stationary -> dt g_ab = 0 -> pt conserved
    dpphi_new = np.zeros_like(pphi) # Metric is axisymmetric -> dphi g_ab = 0 -> pphi conserved
    
    # Derivatives of Sigma and Delta
    d_sigma_dr = 2.0 * r
    d_sigma_dth = -a2 * np.sin(2.0 * theta)
    d_delta_dr = 2.0 * r - 2.0 * M
    # d_delta_dth = 0.0
    
    # Analytical derivatives of inverse metric components
    
    # d/dr g^rr
    dr_g_rr = (d_delta_dr * sigma - delta * d_sigma_dr) * (inv_sigma**2)
    
    # d/dth g^rr
    dth_g_rr = -delta * d_sigma_dth * (inv_sigma**2)
    
    # d/dr g^thth
    dr_g_thth = -d_sigma_dr * (inv_sigma**2)
    
    # d/dth g^thth
    dth_g_thth = -d_sigma_dth * (inv_sigma**2)
    
    # g^tph = K / (delta sigma) where K = -2Mra
    K = -2.0 * M * r * a
    dK_dr = -2.0 * M * a
    denom_tph = delta * sigma
    d_denom_tph_dr = d_delta_dr * sigma + delta * d_sigma_dr
    dr_g_tph = (dK_dr * denom_tph - K * d_denom_tph_dr) / (denom_tph**2)
    
    # d/dth g^tph
    dth_g_tph = -K * (delta * d_sigma_dth) / (denom_tph**2)
    
    # g^tt
    Num_tt = - ( (r2 + a2)**2 - delta * a2 * sin2_theta )
    
    d_Num_tt_dr = - ( 2.0 * (r2 + a2) * 2.0 * r - d_delta_dr * a2 * sin2_theta )
    d_Num_tt_dth = - ( -delta * a2 * 2.0 * sin_theta * cos_theta )
    
    dr_g_tt = (d_Num_tt_dr * denom_tph - Num_tt * d_denom_tph_dr) / (denom_tph**2)
    dth_g_tt = (d_Num_tt_dth * denom_tph - Num_tt * (delta * d_sigma_dth)) / (denom_tph**2)
    
    # g^phph
    Num_pp = delta - a2 * sin2_theta
    Denom_pp = delta * sigma * sin2_theta
    
    d_Num_pp_dr = d_delta_dr
    d_Num_pp_dth = -2.0 * a2 * sin_theta * cos_theta
    
    d_Denom_pp_dr = d_delta_dr * sigma * sin2_theta + delta * d_sigma_dr * sin2_theta
    d_Denom_pp_dth = delta * d_sigma_dth * sin2_theta + delta * sigma * 2.0 * sin_theta * cos_theta
    
    dr_g_phph = (d_Num_pp_dr * Denom_pp - Num_pp * d_Denom_pp_dr) / (Denom_pp**2)
    dth_g_phph = (d_Num_pp_dth * Denom_pp - Num_pp * d_Denom_pp_dth) / (Denom_pp**2)
    
    # dp_r = -0.5 * sum( d_r g^ab * p_a * p_b )
    term_tt = dr_g_tt * pt**2
    term_rr = dr_g_rr * pr**2
    term_thth = dr_g_thth * ptheta**2
    term_phph = dr_g_phph * pphi**2
    term_tph = 2.0 * dr_g_tph * pt * pphi
    
    dpr_new = -0.5 * (term_tt + term_rr + term_thth + term_phph + term_tph)
    
    # dp_theta
    term_tt_th = dth_g_tt * pt**2
    term_rr_th = dth_g_rr * pr**2
    term_thth_th = dth_g_thth * ptheta**2
    term_phph_th = dth_g_phph * pphi**2
    term_tph_th = 2.0 * dth_g_tph * pt * pphi
    
    dptheta_new = -0.5 * (term_tt_th + term_rr_th + term_thth_th + term_phph_th + term_tph_th)
    
    derivs = np.stack([dt, dr_coord, dtheta, dphi, dpt_new, dpr_new, dptheta_new, dpphi_new], axis=1)
    
    if was_1d:
        return derivs[0]
    return derivs
