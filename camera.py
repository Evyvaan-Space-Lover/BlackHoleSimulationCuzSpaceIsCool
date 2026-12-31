import numpy as noom

class cam:
    def __init__(self, space, r=30.0, theta=noom.pi/2, phi=0.0, fov=60.0, width=640,height=480):
        self.space = space
        self.position = noom.array([0.0, r, theta, phi])
        self.fov = noom.deg2rad(fov)
        self.width = width #ur mom has a lot of this surely
        self.height = height
        self.tetrad = self._build_tetrad()
    
    def _build_tetrad(self):
        x = self.position
        gi = self.space.inverseMetric(x)
        g = self.space.metric(x)
        r = x[1]
        theta= x[2]

        s = noom.sin(theta)



        alpha = 1.0 / noom.sqrt(-gi[0, 0])
        omega = -gi[0, 3] / gi[0, 0]

        e0 = noom.array([1.0 / alpha, 0.0, 0.0, omega / alpha])
        e1 = noom.array([0.0, noom.sqrt(gi[1, 1]), 0.0, 0.0])
        e2 = noom.array([0.0, 0.0, noom.sqrt(gi[2, 2]), 0.0])

        norm_phi = noom.sqrt(g[3, 3] + 2 * omega * g[0, 3] + omega**2 * g[0, 0])
        e3 = noom.array([0.0, 0.0, 0.0, 1.0 / norm_phi])

        tetrad = noom.array([e0, e1, e2, e3])
        inner = tetrad @ g @ tetrad.T
        target = noom.diag([-1.0, 1.0, 1.0, 1.0])


        return tetrad

    def pixelMomentum(self, px, py):
        aspect = self.width / self.height
        scale = noom.tan(self.fov / 2)

        x = (2 * (px + 0.5) / self.width - 1) * aspect * scale
        y = (1 - 2 * (py + 0.5) / self.height) * scale



        direction = noom.array([1.0, -y, x])
        direction /=noom.linalg.norm(direction)

        local = noom.array([1.0, direction[0], direction[1], direction[2]])
        
        
        p = local @ self.tetrad
        return self.space.metric(self.position) @ p

    def pixelRay(self, px, py):
        p =self.pixelMomentum(px, py)
        return self.position.copy(), p

    