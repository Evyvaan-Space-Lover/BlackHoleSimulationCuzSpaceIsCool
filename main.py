import argparse
import numpy as noom

from physics import Spacetime

def orbitToCartesian(sol):
    r = sol.y[1]
    theta = sol.y[2]
    phi = sol.y[3]

    return noom.column_stack(r*noom.sin(theta)*noom.cos(phi), r*noom.sin(theta)*noom.sin(phi), r*noom.cos(theta))

def makeDisk(pv, inner, outer, samples=240):
    radii = noom.linspace(inner, outer, 48)
    angles = noom.linspace(0, 2*noom.pi, samples)

    rr, aa = noom.meshgrid(radii, angles, indexing="ij")

    x = rr*noom.cos(aa)
    y = rr*noom.sin(aa)
    z = noom.zeros_like(x)

    disk = pv.StructuredGrid(x, y, z)
    disk.point_data["brightness"] = (inner/rr)**2

    return disk

def main():
    parser = argparse.ArgumentParser(description="3D black hole")

    parser.add_argument("--metric", choices=("schwarzschild", "kerr"), default="schwarzschild")

    parser.add_argument("--spin", type=float, default=0.7, help="Kerr a/M; ignored for Schwarzschild")

    parser.add_argument("--mass", type=float, default=1.0)

    parser.add_argument("--direction", type=int, choices=(-1, 1),default=1)

    args = parser.parse_args()

    
    import pyvista as pv

    space = Spacetime(args.metric,M=args.mass,a=args.spin)

    r_h = space.horizon
    r_isco = space.isco_radius(args.direction)

    orbit_radius = max(9.0*space.M,r_isco + 2.0*space.M)

    x0, u0 = space.circOrbit(orbit_radius,direction=args.direction)

    solution = space.integrate(x0,u0,tauMax=260.0,maxStep=0.35)

    orbit_points = orbit_to_cartesian(solution)

    plotter = pv.Plotter(window_size=(1250, 850))

    plotter.set_background("#05070d")

    # Event horizon.
    horizon = pv.Sphere(radius=r_h,theta_resolution=100,phi_resolution=100)

    plotter.add_mesh(horizon, color="#020207",smooth_shading=True, specular=0.9)

    # accretion disk.
    disk = make_disk(pv,max(r_isco, r_h + 0.15*space.M),22*space.M)

    plotter.add_mesh(disk,scalars="brightness",cmap="inferno",opacity=0.88,smooth_shading=True, show_scalar_bar=False)

    path = pv.PolyData(orbit_points)

    path.lines = noom.hstack(([len(orbit_points)], noom.arange(len(orbit_points))))

    plotter.add_mesh(path.tube(radius=0.035*space.M),color="#70e7ff")

    #bg stars (not lensed yet)
    rng = noom.random.default_rng(12)

    directions = rng.normal(size=(650, 3))
    directions /= noom.linalg.norm(directions, axis=1)[:, None]

    stars = pv.PolyData(directions * (34*space.M))

    plotter.add_mesh(stars,color="#dce8ff",point_size=3,render_points_as_spheres=True)

    plotter.add_axes(line_width=1,color="white")

    plotter.show_grid(color="#303846")

    plotter.add_text(
        f"{space.metric.upper()} SPACETIME   |   M={space.M:g}   |   a={space.a:g}\n"
        f"r+={r_h:.3f}M   |   ISCO={r_isco:.3f}M   |   orbit r={orbit_radius:.1f}M\n"
        "Exterior geodesic integration • prescribed thin-disk model • no ray tracing yet",
        position="upper_left",
        font_size=10,
        color="white"
    )

    plotter.camera_position = "iso"
    plotter.show()

    diagnostics = space.diagnostics(solution)

    print("Integration successful:", solution.success)
    print("Solver message:", solution.message)

    print("Maximum |u.u + 1|:",noom.max(noom.abs(diagnostics["normalization"] + 1)))

    print(
        "Energy drift:",
        noom.max(diagnostics["energy"])- noom.min(diagnostics["energy"])
    )

    print(
        "Angular-momentum drift:",
        noom.max(diagnostics["angular_momentum"]) - noom.min(diagnostics["angular_momentum"])
    )


if __name__ == "__main__":
    main()

