import numpy as np
import matplotlib.pyplot as plt

class Checker:
    def __init__(self, resolution, tile_size):
        self.resolution = resolution
        self.tile_size = tile_size
        self.output = None

    def draw(self):
        #  resolution is divisible by 2*tile_size
        if self.resolution % (2 * self.tile_size) != 0:
            raise ValueError("Resolution must be divisible by 2 * tile_size")

        # Create a basic 2x2 checker pattern
        tile = np.zeros((2 * self.tile_size, 2 * self.tile_size))
        tile[self.tile_size:, :self.tile_size] = 1  # Bottom-left
        tile[:self.tile_size, self.tile_size:] = 1  # Top-right
        
        # Tile the pattern to fill the resolution by repeating it 
        num_repeats = self.resolution // (2 * self.tile_size)
        checkerboard = np.tile(tile, (num_repeats, num_repeats))
        
        self.output = checkerboard
        return self.output.copy()

    def show(self):
        if self.output is None:
            self.draw()
        plt.imshow(self.output, cmap='gray', vmin=0, vmax=1)
        plt.axis('off')
        plt.show()


class Circle:
    def __init__(self, resolution, radius, position):
        self.resolution = resolution
        self.radius = radius
        self.position = position   # (x, y)
        self.output = None

    def draw(self):
        # Use ogrid for correct coordinate
        y, x = np.ogrid[:self.resolution, :self.resolution]
        
        # Calculate distance from center
        center_x, center_y = self.position
        dist_sq = (x - center_x)**2 + (y - center_y)**2
        
        # Create binary circle 
        circle = (dist_sq <= self.radius**2).astype(float)
        self.output = circle
        
        return self.output.copy()

    def show(self):
        if self.output is None:
            self.draw()
        plt.imshow(self.output, cmap='gray', vmin=0, vmax=1)
        plt.axis('off')
        plt.show()


class Spectrum:
    def __init__(self, resolution):
        self.resolution = resolution
        self.output = None

    def draw(self):
        # Create coordinate arrays
        x = np.linspace(0, 1, self.resolution)
        y = np.linspace(0, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        R = X        
        G = Y        
        B = 1 - X      
        
        # Stack channels to create RGB image
        self.output = np.stack([R, G, B], axis=-1) # To make it 3d
        return self.output.copy()

    def show(self):
        if self.output is None:
            self.draw()
        plt.imshow(self.output)
        plt.axis('off')
        plt.show()