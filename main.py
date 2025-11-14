from pattern import Checker, Circle, Spectrum
from generator import ImageGenerator
import os

def main():
    print("=== Testing Pattern Generation ===")
    
    # Test Checkerboard
    print("1. Testing Checkerboard pattern...")
    checker = Checker(resolution=200, tile_size=25)
    checker.draw()
    checker.show()
    
    # Test Circle
    print("2. Testing Circle pattern...")
    circle = Circle(resolution=200, radius=40, position=(100, 70))
    circle.draw()
    circle.show()
    
    # Test Spectrum
    print("3. Testing RGB Spectrum...")
    spectrum = Spectrum(resolution=200)
    spectrum.draw()
    spectrum.show()
    
    # Test Image Generator 
    print("4. Testing Image Generator...")
    
    data_path = "exercise_data"  
    label_path = "Labels.json"  
    
    if os.path.exists(data_path) and os.path.exists(label_path):
        gen = ImageGenerator(
            file_path=data_path,
            label_path=label_path,
            batch_size=9,
            image_size=[32, 32, 3],
            rotation=True,
            mirroring=True,
            shuffle=True
        )
        
        print(f"Current epoch: {gen.current_epoch()}")
        gen.show()
        print(f"Current epoch after showing batch: {gen.current_epoch()}")
    else:
        print("Image generator test skipped - data files not found")
        print(f"Looking for: {data_path} and {label_path}")

if __name__ == "__main__":
    main()