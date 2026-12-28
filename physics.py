import numpy as noom
from scipy.integrate import solve_ivp


class Spacetime:
    def __init__(self, metric="schwarzschild", M=1.0, a=0.0):
        self.metric = metric.lower()
        self.M = M
        self.a = 0.0 if self.metric == "swarzschild" else a


    @property
    def horizon(self):
        return self.M + noom.sqrt(self.M**2 - self.a**2)

    def g(self, x):
        t, r, th, ph = x
        M, a = self.M, self.a

        S = r**2 + a**2 * noom.cos(th)**2
        D = r**2 - 2*M*r + a**2
        A = (r**2 + a**2)**2 - a**2*D*noom.sin(th)**2

        #r should be less than or equal to the horizon

        g = noom.zeros((4, 4))

        g[0, 0] = -(1 - 2*M*r/S)
        g[0, 3] = g[3, 0] = -2*M*a*r*noom.sin(th)**2/S
        g[1, 1] = S/D
        g[2, 2] = S
        g[3, 3] = A*noom.sin(th)**2/S

        return g

    def christoffel(self, x):
        g = self.g(x)
        inv_g = np.linalg.inv(g)
        dg = noom.zeros((4, 4, 4))

        for goon in (1, 2):
            h = 1e-5 * max(1.0, abs(x[goon]))
            xp, xm = x.copy(), x.copy()
            xp[goon] += h
            xm[goon] -= h
            dg[goon] = (self.g(xp) - self.g(xm)) / (2*h)

        gamma = noom.zeros((4, 4, 4))

        for mu in range(4):
            for alpha in range(4):
                for beta in range(4):
                    total = 0.0

                    for nu in range(4):
                        total += 0.5 * inv_g[mu, nu] * (dg[alpha, nu, beta] + dg[beta, nu, alpha] - dg[nu, alpha, beta])

                        gamma[mu, alpha, beta] = total

        return gamma

    def initial_velocity(self, x, spatial, kind="massive"):

        g=self.g(x)
        ur, uth, uph, =spatial

        if kind == "massive":
            target = -1.0
        else:
            target = 0.0

        A = g[0, 0]
        B = 2*g[0, 3]*uph
        C = (g[1, 1]*ur**2 + g[2, 2]*uth**2 + g[3, 3]*uph**2 - target)

        roots = noom.roots([A, B, C])
        valid = [z.real for z in roots if noom.isreal(z) and z.real > 0]

        return noom.array([max(valid), ur, uth, uph])

    def integrate(self, x0, u0, kind="massive", duration=1000, steps=3000):
        y0 = noom.concatenate([x0, u0])

        stopR = self.horizon * 1e-3

        def equations(lam, y):
            x, u = y[:4], y[4:]
            gamma = self.christoffel(x)
            
            acceleration = -noom.einsum("muab,a,b->mu", gamma, u, u)    
            return noom.concatenate([u, acceleration])

        def horizon_event(lam, y):
            r = y[1]
            return r - stopR

        horizon_event.terminal = True
        horizon_event.direction = -1

        result = solve_ivp(
            equations,
            (0, duration),
            y0,
            method="DOP853",
            rtol=1e-9,
            atol=1e-11,
            max_step=0.5,
            events=horizon_event,
            dense_output=False
        )

        return {
            "norm": np.array(norm),
            "energy": np.array(energy),
            "angular_momentum": np.array(angular_momentum)
        }
    