
"""
Numerical Integrator module.

Provides Runge-Kutta methods for solving Ordinary Differential Equations (ODEs).
"""

import numpy as np

def step_rk4(deriv_func, state, dt, *args):
    """
    Performs a single 4th-order Runge-Kutta (RK4) integration step.
    
    Args:
        deriv_func (callable): Function that takes (state, *args) and returns derivatives (dstate/dt).
        state (np.ndarray): Current state vector.
        dt (float): Time step size.
        *args: Additional arguments passed to the derivative function.
        
    Returns:
        np.ndarray: Updated state vector after one step.
    """
    k1 = deriv_func(state, *args)
    k2 = deriv_func(state + 0.5*dt*k1, *args)
    k3 = deriv_func(state + 0.5*dt*k2, *args)
    k4 = deriv_func(state + dt*k3, *args)
    
    return state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)

def solve_geodesic(deriv_func, initial_state, dt, steps, *args):
    """
    Solves for the geodesic trajectory over a fixed number of steps.
    
    Args:
        deriv_func (callable): Derivative function.
        initial_state (np.ndarray): Initial state vector.
        dt (float): Time step.
        steps (int): Total number of steps.
        *args: Additional arguments for derivative function.

    Returns:
        np.ndarray: Trajectory array of shape (steps+1, dims).
    """
    dims = len(initial_state)
    trajectory = np.zeros((steps + 1, dims))
    trajectory[0] = initial_state
    
    current_state = initial_state.copy()
    
    for i in range(steps):
        current_state = step_rk4(deriv_func, current_state, dt, *args)
        trajectory[i+1] = current_state
        
        # Safety check: if we hit the singularity or horizon too closely, stop?
        # r is state[1]
        if current_state[1] < 2.0 * args[0]: # args[0] is M usually
             # Hit event horizon
             trajectory[i+1:] = current_state # Fill rest with last state
             break
             
    return trajectory

