import numpy as noom 

class Spacetime:
    def __init__(self, M=1.0, a=0.9):
        self.M = float(M)
        self.a = float(a)
    
    @property
    def horizon(self):
        return self.M + noom.sqrt(self.M**2-self.a**2)

    @property
    def innerHorizon(self):
        return self.M - noom.sqrt(self.M**2-self.a**2)

    def _terms(self, x):
        _, r, theta, _ = x
        s, c = noom.sin(theta), noom.cos(theta)
        sigma = r*r+self.a*self.a*c*c
        delta = r*r-2*self.M*r+self.a*self.a
        A = (r*r+self.a*self.a)**2-self.a*self.a*delta*s*s

        return r, theta, s, c, sigma, delta, A

    def metric(self, x):
        r, theta, s, c, sigma, delta, A = self._terms(x)

        g = noom.zeros((4, 4))

        g[0, 0] = -(1-2*self.M*r/sigma)
        g[0, 3] = g[3, 0] = -2*self.M*r*self.a*s*s/sigma
        g[1, 1] = sigma/delta
        g[2, 2] = sigma
        g[3, 3] = A*s*s/sigma
        
        return g

    def inverseMetric(self, x):
        
        r, theta, s, c, sigma, delta, A = self._terms(x)

        g = noom.zeros((4, 4))

        g[0,0] = -A/(sigma*delta)
        g[0,3] = g[3,0] = -2*self.M*r*self.a/(sigma*delta)
        g[1,1], g[2,2] = delta/sigma, 1/sigma
        g[3,3] = (delta-self.a*self.a*s*s)/(sigma*delta*s*s)
        return g

    def inverseMetricDerivatives(self, x):
        r, theta, s, c, sigma, delta, A = self._terms(x)

        a = self.a
        M = self.M
        sr = 2*r
        st = -2*a*a*s*c

        dr = 2*r-2*M
        dt = -2*a*a*s*c

        Ar = 4*r*(r*r+a*a)-a*a*dr*s*s
        At = -a*a*dt*s*s-2*a*a*delta*s*c

        D = sigma*delta

        Dr = sr*delta+sigma*dr
        Dt = st*delta+sigma*dt

        out = noom.zeros((2, 4, 4))

        def quotient(n, nr, nt):
            return (nr/D-n*Dr/D**2, nt/D-n*Dt/D**2)

        vals = [
            (-A, Ar, At),
            (-2*M*r*a, -2*M*a, 0.0),
            (delta, dr, dt),
            (1.0, 0.0, 0.0),
            (delta-a*a*s*s, dr, dt-2*a*a*s*c)
        ]

        q = [quotient(*v) for v in vals]
        out[0, 0, 0], out[1, 0, 0] = q[0]
        out[0, 0, 3] = out[0, 3, 0] = q[1][0]
        out[1, 0, 3] = out[1, 3, 0] = q[1][1]
        out[0, 1, 1] = (dr*sigma-delta*sr)/sigma**2
        out[1, 1, 1] = (dt*sigma-delta*st)/sigma**2
        out[0,2,2], out[1,2,2] = -sr/sigma**2, -st/sigma**2
        n = delta-a*a*s*s
        den = sigma*delta*s*s
        nr, nt = dr, dt-2*a*a*s*c
        denr, dent = Dr*s*s, Dt*s*s+2*sigma*delta*s*c
        out[0,3,3] = nr/den-n*denr/den**2
        out[1,3,3] = nt/den-n*dent/den**2
        return out

    def hamiltonian(self, x, p):
        return 0.5*p @ self.inverseMetric(x) @ p

    def hamiltonian_rhs(self, _, y):
        x = y[:4]
        p = y[4:]

        gi = self.inverseMetric(x)
        dx = gi @ p
        derivs = self.inverseMetricDerivatives(x)
        dp = noom.zeros(4)

        dp[1] = -0.5*p @ derivs[0] @ p
        dp[2] = -0.5*p @ derivs[1] @ p

        return noom.concatenate((dx, dp))

    def nullError(self, x, p):
        return 2*self.hamiltonian(x, p)
    




