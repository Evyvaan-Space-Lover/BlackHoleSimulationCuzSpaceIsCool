import numpy as noom
from spacetime import Spacetime

space = Spacetime(M=1.0, a=0.9)
x = noom.array([0.0, 10.0, noom.pi/2, 0.0])

# g = space.metric(x)
# gi = space.inverseMetric(x)
# gi_check = noom.linalg.inv(g)

# print("Metric:\n", g)
# print("Our inverse:\n", gi)
# print("NumPy inverse:\n", gi_check)
# print("Product g @ gi:\n", g @ gi)
# print("Maximum inverse difference:", noom.max(noom.abs(gi - gi_check)))


# x = noom.array([0.0, 10.0, noom.pi/2, 0.0])
# p_t, p_theta, p_phi = -1.0, 0.0, 0.0

# gi = space.inverseMetric(x)
# A = gi[1,1]
# B = gi[0,0]*p_t**2
# C = 2*gi[0,3]*p_t*p_phi + gi[3,3]*p_phi**2 + gi[2,2]*p_theta**2

# p_r = noom.sqrt(-(B+C)/A)
# p = noom.array([p_t, p_r, p_theta, p_phi])

# print("Photon momentum:", p)
# print("Hamiltonian:", space.hamiltonian(x,p))
# print("Null error:", space.nullError(x,p))

# #geodecis test time

# from geodesics import integrateRay

# solution = integrateRay(space, x, p, affine_max=20.0)

# print("Integration successful:", solution.success)
# print("Integration message:", solution.message)
# print("Points calculated:", len(solution.t))
# print("Final radius:", solution.y[1,-1])

# errors = noom.array([space.nullError(solution.y[:4,i], solution.y[4:,i]) for i in range(len(solution.t))])

# print("Maximum null error:", noom.max(noom.abs(errors)))
# print("Final null error:", errors[-1])



# print("Initial p_t:", solution.y[4,0])
# print("Final p_t:", solution.y[4,-1])
# print("Initial p_phi:", solution.y[7,0])
# print("Final p_phi:", solution.y[7,-1])
# print("p_t drift:", solution.y[4,-1]-solution.y[4,0])
# print("p_phi drift:", solution.y[7,-1]-solution.y[7,0])

# from camera import cam

# space = Spacetime(M=1.0, a=0.9)
# camera = cam(space, r=30.0, width=640, height=480)

# print("Tetrad:\n", camera.tetrad)
# print("Centre pixel momentum:", camera.pixelMomentum(319, 239))
# print("Corner pixel momentum:", camera.pixelMomentum(0, 0))


import numpy as noom
from spacetime import Spacetime

space = Spacetime(M=1.0, a=0.9)
x = noom.array([0.0, 3.0, 0.7, 0.0])

analytical = space.inverseMetricDerivatives(x)

for j, coordinate in enumerate((1, 2)):
    h = 1e-5
    xp, xm = x.copy(), x.copy()
    xp[coordinate] += h
    xm[coordinate] -= h
    numerical = (space.inverseMetric(xp) - space.inverseMetric(xm)) / (2*h)

    print(f"\nDerivative with respect to {'r' if j == 0 else 'theta'}:")
    print("Analytical:\n", analytical[j])
    print("Numerical:\n", numerical)
    print("Difference:\n", analytical[j] - numerical)