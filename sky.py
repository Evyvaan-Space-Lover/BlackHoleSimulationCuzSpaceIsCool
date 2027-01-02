import numpy as noom
from PIL import Image, ImageDraw, ImageFont

class Sky:
    def __init__(self, width=2048, height=1024, star_count=900, seed=42):
        self.width = width
        self.height = height
        self.image = self._generate(star_count, seed)
        self.pixels = noom.asarray(self.image)

    def _generate(self, star_count, seed):
        rng = noom.random.default_rng(seed) #they can be so addictng ong, rng games
        image = Image.new("RGB", (self.width, self.height), (3,5, 13))
        draw = ImageDraw.Draw(image)

        for _ in range(star_count):
            theta = noom.arccos(rng.uniform(-1, 1))  # Polar angle
            phi = rng.uniform(0, 2 * noom.pi)  # Azimuth
            x = int((phi / (2 * noom.pi)) * self.width)
            y = int((theta / noom.pi) * self.height)

            brightness = int(rng.integers(90, 256))
            tint = rng.choice([0, 1, 2])
            color = [brightness, brightness, brightness]
            color[tint] = min(255, brightness + int(rng.integers(0, 55)))
            radius = rng.choice([0,0, 0, 1, 1, 2])
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tuple(color))

            return image

    def sample(self, theta, phi):
        u = (phi % (2 * noom.pi)) / (2 * noom.pi)
        v = noom.clip(theta / noom.pi, 0, 1)   

        x = int(u * self.width) % self.width
        y = min(int(v * self.height), self.height - 1)


        return self.pixels[y, x]   