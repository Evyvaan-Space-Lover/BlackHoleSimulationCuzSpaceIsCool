
from spacetime import Spacetime
from camera import cam
from renderer import Renderer


def main():
    space = Spacetime(M=1.0, a=0.9)
    camera = cam(space, r=30.0, fov=60.0, width=48, height=36)
    renderer = Renderer(camera, r_max=100.0, affine_max=250.0)

    print("Kerr black hole ray tracer")
    print(f"Spin: {space.a}")
    print(f"Event horizon: {space.horizon:.6f}")
    print(f"Camera radius: {camera.position[1]}")
    print(f"Resolution: {camera.width}x{camera.height}")
    print("Tracing photons...")

    renderer.save("raytraced.png")


if __name__ == "__main__":
    main()
