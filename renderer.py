import numpy as noom
from PIL import Image
from geodesics import integrateRay
from sky import Sky


class Renderer:
    def __init__(self, camera, r_max=100.0, affine_max=250.0):
        self.camera = camera
        self.r_max = r_max
        self.affine_max = affine_max
        self.sky = Sky()

    def tracePixel(self, px, py):
        x, p = self.camera.pixelRay(px, py)
        solution = integrateRay(self.camera.space, x, p, affine_max=self.affine_max, r_max=self.r_max)

        if not solution.success:
            return (255, 0, 0)

        if solution.t_events[0].size:
            return (0, 0, 0)

        if solution.t_events[1].size:
            theta = solution.y[2, -1]
            phi = solution.y[3, -1]
            return tuple(int(c) for c in self.sky.sample(theta, phi))

        return (15, 5, 25)

    def render(self):
        width, height = self.camera.width, self.camera.height
        pixels = noom.zeros((height, width, 3), dtype=noom.uint8)

        for py in range(height):
            for px in range(width):
                pixels[py, px] = self.tracePixel(px, py)

            if py % 2 == 0:
                print(f"Rendering: {100 * (py + 1) / height:.1f}%")

        return Image.fromarray(pixels, "RGB")

    def save(self, filename="raytraced.png"):
        image = self.render()
        image.save(filename)
        print(f"Saved: {filename}")
        return image
