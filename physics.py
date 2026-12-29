import numpy as noom
from scipy.integrate import solve_ivp


class Spacetime:
    def __init__(self, metric="schwarzschild", M=1.0, a=0.0):
        self.metric = metric.lower().replace(" ", "")
        self.M = float(M)
        self.a = 0.0 if self.metric == "schwarzschild" else float(a)


    @property
    def horizon(self):
        return self.M + noom.sqrt(self.M**2 - self.a**2)

    def g(self, x):
        _, r, theta, _ = x

        s = noom.sin(theta)
        c = noom.cos(theta)

        sigma = r*r + self.a*self.a*c*c
        delta = r*r - 2*self.M*r + self.a*self.a

        g = noom.zeros((4, 4), dtype=float)

        g[0, 0] = -(1 - 2*self.M*r/sigma)
        g[0, 3] = -2*self.M*r*self.a*s*s/sigma
        g[1, 1] = sigma/delta
        g[2, 2] = sigma

        g[3, 3] = s*s*(r*r + self.a*self.a + 2*self.M*r*self.a*self.a*s*s/sigma)\

        return g
    

    def christoffel(self, x):
        _, r, theta, _ = x

        eps = 1e-5 * max(self.M, abs(r), 1.0)
        epsR=min(eps, 0.2*(r-self.horizon))

        dg = noom.zeros((4, 4, 4), dtype=float)

        for goon, fap in ((1, epsR), (2, 1e-5)):
            xp = noom.array(x, dtype=float)
            xm = noom.array(x, dtype=float)

            xp[goon] += fap
            xm[goon] -= fap

            if goon == 2:
                xp[goon] = min(xp[goon], noom.pi - 1e-7)
                xm[goon] = max(xm[goon], 1e-7)
                fap = xp[goon] - xm[goon] / 2

            dg[goon] = (self.g(xp) - self.g(xm)) / (2 * fap)

        inv_g = noom.linalg.inv(self.g(x))
        gamma = noom.zeros((4, 4, 4), dtype=float)

        for mu in range(4):
            for alpha in range(4):
                for beta in range(4):
                    gamma[mu,alpha,beta] = 0.5 * noom.sum(inv_g[mu,nu] * (dg[alpha,nu,beta] + dg[beta,nu,alpha] - dg[nu,alpha,beta]))
                    for nu in range(4)
        return gamma

    def initial_velocity(self, x, spatial, kind="massive"):

        g=self.g(x)
        ur, uth, uphi = map(float, spatial)

        if kind == "massive":
            target = -1.0
        else:
            target = 0.0

        A = g[0, 0]
        B = 2*g[0, 3]*uphi
        C = (g[1, 1]*ur**2 + g[2, 2]*uth**2 + g[3, 3]*uphi**2 - target)

        roots = noom.roots([A, B, C])
        valid = [
            float(root.real)
            for root in roots
            if abs(root.imag) < 1e-10 and root.real < 0
        ]

        return noom.array(
            [min(valid), ur, uth, uphi], dtype=float
        )

    def circOrbit(self, r, direction=1):
        x = noom.array([0.0, float(r), noom.pi/2, 0.0])

        omega = direction * noom.sqrt(self.M) / (r**(3/2) + direction * self.a * noom.sqrt(self.M))

        g = self.g(x)

        norm=-(g[0, 0] + 2*g[0, 3]*omega + g[3, 3]*omega**2)

        ut = 1.0/noom.sqrt(norm)

        u=noom.array([ut, 0.0, 0.0, omega*ut])

        return x, u

    def isco_radius(self, direction=1):
        chi = self.a / self.M

        z1 = 1 + (1-chi*chi)**(1/3)*(1+abs(chi))**(1/3)+(1-abs(chi))**(1/3)

        z2 = noom.sqrt(3*chi*chi + z1*z1)

        if chi >= 0:
            spin_sign=1
        else:
            spin_sign=-1

        branch =direction*spin_sign

        return self.M * (3+z2 - branch*noom.sqrt((3-z1)*(3+z1+2*z2)))
    

    def integrate(self, x0, u0, tauMax=200.0, maxStep=0.5, rtol=1e-9, atol=1e-11, stopOffset=0.02):
        x0 = noom.asarray(x0, dtype=float)
        u0 = noom.asarray(u0, dtype=float)

        stopR = self.horizon + stopOffset* self.M

        y0 = noom.concatenate((x0, u0))

        def equations(_, y):
            x=y[:4].copy()
            u=y[4:].copy()

            x[1] = max(x[1], self.horizon + 1e-7*self.M)

            x[2] = noom.clip(x[2], 1e-7, noom.pi-1e-7)

            gamma = self.christoffel(x)

            acceleration = -noom.einsum("mab,a,b->m", gamma, u, u)

            return noom.concatenate((u, acceleration))

        def hit_stop_radius(_, y):
            return y[1] - stopR

        hit_stop_radius.terminal = True
        hit_stop_radius.direction = -1

        return solve_ivp(equations, (0.0, float(tauMax)), y0, method="DOP853", events=hit_stop_radius, max_step=float(maxStep), rtol=rtol, atol=atol)