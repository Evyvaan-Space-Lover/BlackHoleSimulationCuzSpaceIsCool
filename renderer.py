import numpy as noom
from PIL import Image
from geodesics import integrateRay



class Renderer:
    def __init__(self, camera, r_max=100.0, affine_max=250.0):
        self.camera = camera
        self.r_max = r_max
        self.affine_max = affine_max

    def tracePixel(self, px, py):
        x, p = self.camera.pixelRay(px, py)
        solution = integrateRay(self.camera.space, x, p, self.affine_max, r_max=self.r_max)

        if solution.t_events[0].size:
            return 0
        if solution.t_events[1].size:
            return 1
        if not solution.success:
            return 3
        
        return 2

    def render(self):
        width = self.camera.width
        height = self.camera.height

        pixels = noom.zeros((height, width, 3), dtype=noom.uint8)

        colors = {
            0: (0, 0, 0),
            1: (90, 160, 210),
            2: (180, 60, 130),
            3: (255, 0, 0) #if kaboom
        }

        for py in range(height):
            for px in range(width):
                result = self.tracePixel(px, py)
                pixels[py, px]= colors[result]

            if py % 4 == 0:
                print(f"Rendering: {100 * (py + 1) / height:.1f}%")

        return Image.fromarray(pixels, "RGB")

    def save(self, filename="raytraced.png"):
        image = self.render()
        image.save(filename)
        print(f"Saved: {filename}")
        return image