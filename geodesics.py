import numpy as noom
from scipy.integrate import solve_ivp

def integrateRay(space, x0, p0, affine_max=100.0, max_step=0.2, rtol=1e-9, atol=1e-11, r_max=100.0):
    x0 = noom.asarray(x0, dtype=float)
    p0 = noom.asarray(p0, dtype=float)

    y0 = noom.concatenate((x0, p0))
    stopR = space.horizon + 1e-5* space.M

    def horizonEvent(_, y):
        return y[1] - stopR

    def escapeEvent(_, y):
        return y[1] - r_max


    horizonEvent.terminal = True
    horizonEvent.direction = -1
    escapeEvent.terminal = True
    escapeEvent.direction = 1

    return solve_ivp(space.hamiltonian_rhs, (0.0, -float(affine_max)), y0, method="DOP853", events=(horizon_event, escape_event), max_step=max_step, rtol=rtol, atol=atol)
