import numpy as noom
from spacetime import Spacetime
from geodesics import integrateRay

space = Spacetime(M=1.0, a=0.9)

x0 = noom.array([0.0, 10.0, noom.pi/2, 0.0])

p_t = -1.0
p_theta = 0.0
p_phi = 0.0

gi = space.inverseMetric(x0)

p_r = noom.sqrt(-(gi[0,0]*p_t**2)/gi[1,1])
p0 = noom.array([p_t, p_r, p_theta, p_phi])

print("Initial Hamiltonian:", space.hamiltonian(x0, p0))

solution = integrateRay(
    space, x0, p0,
    affine_max=50.0,
    max_step=0.05,
    rtol=1e-11,
    atol=1e-13
)

print("\nIntegration successful:", solution.success)
print("Integration message:", solution.message)
print("Points calculated:", len(solution.t))
print("Final radius:", solution.y[1,-1])

pt = solution.y[4]
pphi = solution.y[7]

hamiltonians = noom.array([
    space.hamiltonian(solution.y[:4,i], solution.y[4:,i])
    for i in range(len(solution.t))
])

print("\n--- Conservation ---")
print("Maximum energy drift:", noom.max(noom.abs(pt-pt[0])))
print("Maximum angular momentum drift:", noom.max(noom.abs(pphi-pphi[0])))
print("Maximum Hamiltonian error:", noom.max(noom.abs(hamiltonians)))
print("Final Hamiltonian:", hamiltonians[-1])