import numpy as noom
from numba import njit, prange
from PIL import Image


@njit(cache=True, inline="always")
def _rhs(y, pt, pphi, M, a):
    r, theta, phi, pr, ptheta = y
    s = noom.sin(theta)
    c = noom.cos(theta)
    s2 = max(s*s, 1e-24)

    sigma = r*r + a*a*c*c
    delta = r*r - 2*M*r + a*a
    A = (r*r+a*a)**2 - a*a*delta*s*s
    D = sigma*delta

    gtt = -A/D
    gtp = -2*M*r*a/D
    grr = delta/sigma
    gth = 1.0/sigma
    gpp = (delta-a*a*s*s)/(D*s2)

    sr, st = 2*r, -2*a*a*c*s
    dr = 2*r-2*M
    Ar = 4*r*(r*r+a*a)-a*a*dr*s*s
    At = -2*a*a*delta*s*c
    Dr = sr*delta+sigma*dr
    Dt = st*delta

    gtt_r = -Ar/D+A*Dr/(D*D)
    gtt_t = -At/D+A*Dt/(D*D)
    n = -2*M*r*a
    gtp_r = -2*M*a/D-n*Dr/(D*D)
    gtp_t = -n*Dt/(D*D)

    grr_r = (dr*sigma-delta*sr)/(sigma*sigma)
    grr_t = -delta*st/(sigma*sigma)
    gth_r = -sr/(sigma*sigma)
    gth_t = -st/(sigma*sigma)

    n = delta-a*a*s*s
    nr, nt = dr, -2*a*a*s*c
    den = D*s2
    denr = Dr*s2
    dent = Dt*s2+2*D*s*c
    gpp_r = nr/den-n*denr/(den*den)
    gpp_t = nt/den-n*dent/(den*den)

    out = noom.empty(5, dtype=noom.float64)
    out[0] = -grr*pr
    out[1] = -gth*ptheta
    out[2] = -(gtp*pt+gpp*pphi)
    out[3] = 0.5*(gtt_r*pt*pt+2*gtp_r*pt*pphi+grr_r*pr*pr+gth_r*ptheta*ptheta+gpp_r*pphi*pphi)
    out[4] = 0.5*(gtt_t*pt*pt+2*gtp_t*pt*pphi+grr_t*pr*pr+gth_t*ptheta*ptheta+gpp_t*pphi*pphi)
    return out


@njit(cache=True, inline="always")
def _dp_step(y, pt, pphi, M, a, h, stop_r, rtol, atol):
    k1 = _rhs(y, pt, pphi, M, a)
    z = y+h*(0.2*k1)
    if z[0] <= stop_r:
        return y, 0.0, True
    k2 = _rhs(z, pt, pphi, M, a)

    z = y+h*((3/40)*k1+(9/40)*k2)
    if z[0] <= stop_r:
        return y, 0.0, True
    k3 = _rhs(z, pt, pphi, M, a)

    z = y+h*((44/45)*k1-(56/15)*k2+(32/9)*k3)
    if z[0] <= stop_r:
        return y, 0.0, True
    k4 = _rhs(z, pt, pphi, M, a)

    z = y+h*((19372/6561)*k1-(25360/2187)*k2+(64448/6561)*k3-(212/729)*k4)
    if z[0] <= stop_r:
        return y, 0.0, True
    k5 = _rhs(z, pt, pphi, M, a)

    z = y+h*((9017/3168)*k1-(355/33)*k2+(46732/5247)*k3+(49/176)*k4-(5103/18656)*k5)
    if z[0] <= stop_r:
        return y, 0.0, True
    k6 = _rhs(z, pt, pphi, M, a)

    y5 = y+h*((35/384)*k1+(500/1113)*k3+(125/192)*k4-(2187/6784)*k5+(11/84)*k6)
    if y5[0] <= stop_r:
        return y, 0.0, True
    k7 = _rhs(y5, pt, pphi, M, a)

    y4 = y+h*((5179/57600)*k1+(7571/16695)*k3+(393/640)*k4-(92097/339200)*k5+(187/2100)*k6+(1/40)*k7)

    err = 0.0
    for j in range(5):
        scale = atol+rtol*max(abs(y[j]), abs(y5[j]))
        q = (y5[j]-y4[j])/scale
        err += q*q

    return y5, noom.sqrt(err/5), False


@njit(cache=True, inline="always")
def _sky_sample(sky, theta, phi):
    h, w, _ = sky.shape
    x = int((phi % (2*noom.pi))/(2*noom.pi)*w) % w
    y = min(int(noom.clip(theta/noom.pi, 0, 1)*h), h-1)
    return sky[y, x]


@njit(cache=True, inline="always")
def _disk_colour(r, pt, pphi, M, a, rin):
    omega = noom.sqrt(M)/(r**1.5+a*noom.sqrt(M))
    s = 1.0
    gtt = -(1-2*M/r)
    gtp = -2*M*a/r
    gpp = r*r+a*a+2*M*a*a/r
    norm = -(gtt+2*omega*gtp+omega*omega*gpp)
    if norm <= 0:
        return noom.array([0.0, 0.0, 0.0])
    ut = 1/noom.sqrt(norm)
    energy = max(-pt, 1e-12)
    lam = pphi/energy
    redshift = 1/(ut*(1-omega*lam))
    redshift = noom.clip(redshift, 0.15, 2.5)

    temp = 11000*(rin/r)**0.75*redshift
    temp = noom.clip(temp, 1800, 18000)

    t = temp/100
    if t <= 66:
        red = 255.0
        green = 99.4708*noom.log(max(t, 1e-6))-161.1196
        blue = 0.0 if t <= 19 else 138.5177*noom.log(t-10)-305.0448
    else:
        red = 329.6987*((t-60)**-0.1332)
        green = 288.1222*((t-60)**-0.0755)
        blue = 255.0

    brightness = redshift**4*(rin/r)**0.35
    return noom.array([
        noom.clip(red, 0, 255),
        noom.clip(green, 0, 255),
        noom.clip(blue, 0, 255)
    ])*brightness


@njit(cache=True)
def _trace_one(y, pt, pphi, sky, M, a, rin, rout, rmax, affine_max, max_step):
    horizon = M+noom.sqrt(max(M*M-a*a, 0.0))
    stop_r = horizon+1e-3*M
    h = 0.04
    affine = 0.0
    old_theta = y[1]

    for _ in range(5000):
        if affine >= affine_max:
            break
        h = min(h, max_step, affine_max-affine)

        nxt, err, stopped = _dp_step(y, pt, pphi, M, a, h, stop_r, 2e-6, 1e-8)
        if stopped:
            return noom.zeros(3)

        if err <= 1.0:
            y = nxt
            affine += h

            if (old_theta-noom.pi/2)*(y[1]-noom.pi/2) <= 0 and old_theta != y[1]:
                r = y[0]
                if rin <= r <= rout:
                    return _disk_colour(r, pt, pphi, M, a, rin)
            old_theta = y[1]

            if y[0] >= rmax:
                return _sky_sample(sky, y[1], y[2])

        factor = 4.0 if err == 0 else 0.9*err**-0.2
        h *= noom.clip(factor, 0.2, 4.0)
        h = max(h, 1e-5)

    return noom.zeros(3)

@njit(parallel=True, cache=True)
def _render(pixels, rays, sky, M, a, rin, rout, rmax, affine_max, max_step):
    height, width, _ = pixels.shape
    for y in prange(height):
        for x in range(width):
            ray = rays[y, x]
            colour = _trace_one(
                ray[0:5], ray[5], ray[6],
                sky, M, a, rin, rout, rmax, affine_max, max_step
            )
            for c in range(3):
                pixels[y, x, c] = noom.uint8(noom.clip(colour[c], 0, 255))


class Renderer:
    def __init__(self, camera, r_max=100.0, affine_max=180.0, max_step=0.5, disk_outer=20.0):
        self.camera = camera
        self.space = camera.space
        self.r_max = float(r_max)
        self.affine_max = float(affine_max)
        self.max_step = float(max_step)
        self.disk_outer = float(disk_outer)

    def render(self, sky=None):
        if sky is None:
            from sky import Sky
            sky = Sky()

        h, w = self.camera.height, self.camera.width
        rays = noom.zeros((h, w, 7), dtype=noom.float64)

        for y in range(h):
            for x in range(w):
                _, p = self.camera.pixelRay(x, y)
                rays[y, x, 0:5] = [self.camera.position[1], self.camera.position[2], self.camera.position[3], p[1], p[2]]
                rays[y, x, 5] = p[0]
                rays[y, x, 6] = p[3]

        a, M = self.space.a, self.space.M
        z1 = 1+((1-a*a)**(1/3))*((1+a)**(1/3)+(1-a)**(1/3))
        z2 = noom.sqrt(3*a*a+z1*z1)
        rin = M*(3+z2-noom.sqrt((3-z1)*(3+z1+2*z2)))
        rin = max(rin, self.space.horizon+0.02*M)

        output = noom.zeros((h, w, 3), dtype=noom.uint8)
        _render(output, rays, sky.pixels, M, a, rin, self.disk_outer, self.r_max, self.affine_max, self.max_step)
        self.image = Image.fromarray(output, "RGB")
        return self.image

    def save(self, filename="raytraced.png", sky=None):
        image = self.render(sky)
        image.save(filename)
        return filename