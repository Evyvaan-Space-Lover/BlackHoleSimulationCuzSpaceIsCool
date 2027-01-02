import time
from spacetime import Spacetime
from camera import cam
from rendererWithAura import Renderer
from sky import Sky


def main():
    space = Spacetime(M=1.0, a=0.9)
    camera = cam(
        space,
        r=30.0,
        theta=1.15,
        fov=55.0,
        width=320,
        height=240
    )

    sky = Sky()
    renderer = Renderer(
        camera,
        r_max=100.0,
        affine_max=180.0,
        max_step=0.5,
        disk_outer=20.0
    )

    print("Kerr ray tracer")
    print(f"Spin: {space.a}")
    print(f"Horizon: {space.horizon:.6f}")
    print(f"Resolution: {camera.width}x{camera.height}")
    print("Rendering...")

    start = time.perf_counter()
    renderer.save("raytraced.png", sky)
    elapsed = time.perf_counter() - start

    print("Saved raytraced.png")
    print(f"Render time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()