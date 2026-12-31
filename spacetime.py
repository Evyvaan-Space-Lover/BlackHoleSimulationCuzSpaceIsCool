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

    def metric(self, x):
        _, r, theta, _ = x

        s = noom.sin(theta)
        c= noom.cos(theta)

        sigma = r*r+self.a*self.a*c*c #me fr
        delta = r*r-2*self.M*r+self.a*self.a
        A = (r*r+self.a*self.a)**2-self.a*self.a*delta*s*s
        g = noom.zeros((4, 4))

        g[0, 0] = -(1-2*self.M*r/sigma)
        g[0, 3] = g[3, 0] = -2*self.M*r*self.a*s*s/sigma
        g[1, 1] = sigma/delta
        g[2, 2] = sigma
        g[3, 3] = A*s*s/sigma
        
        return g

    def inverseMetric(self, x):
        _, r, theta, _ = x
        s, c = noom.sin(theta), noom.cos(theta)
        sigma = r*r+self.a*self.a*c*c
        delta = r*r-2*self.M*r+self.a*self.a
        A = (r*r+self.a*self.a)**2-self.a*self.a*delta*s*s

        g = noom.zeros((4, 4))

        g[0,0] = -A/(sigma*delta)
        g[0,3] = g[3,0] = -2*self.M*r*self.a/(sigma*delta)
        g[1,1], g[2,2] = delta/sigma, 1/sigma
        g[3,3] = (delta-self.a*self.a*s*s)/(sigma*delta*s*s)
        return g

    def hamiltonian(self, x, p):
        return 0.5*p @ self.inverseMetric(x) @ p

    def hamiltonian_rhs(self, _, y):
        x, p = y[:4], y[4:]
        gi = self.inverseMetric(x)
        dx = gi @ p
        dp = noom.zeros(4)

        for RaceCars in (1, 2):
            h = 1e-5*max(1.0, abs(x[RaceCars]), self.M)
            xp = x.copy()
            xm = x.copy()
            xp[RaceCars] += h
            xm[RaceCars] -= h

            dgi = (self.inverseMetric(xp) - self.inverseMetric(xm))/(2*h)
            dp[RaceCars] = -0.5*p @ dgi @ p

        return noom.concatenate((dx, dp))

    def nullError(self, x, p):
        return 2*self.hamiltonian(x, p)
    




