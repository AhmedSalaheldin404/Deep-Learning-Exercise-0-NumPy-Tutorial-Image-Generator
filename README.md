# Deep-Learning-Exercise-0-NumPy-Tutorial-Image-Generator
This repository contains the solution for **Deep Learning Exercise 0 (DL E)**, focusing on Python and NumPy fundamentals.  
The exercise is divided into two main parts: pattern generation using NumPy and implementing a custom ImageGenerator for data handling and augmentation.

## ✦ Part 1: NumPy Pattern Generation
Includes the implementation of three pattern classes:
- **Checker**: Generates a checkerboard pattern using NumPy array operations.
- **Circle**: Creates a binary circle mask using meshgrid and distance formulas.
- **Spectrum**: Builds an RGB spectrum image where each channel varies smoothly.

All patterns are generated without using loops, relying only on vectorized NumPy operations.

## ✦ Part 2: Image Generator
Implements an **ImageGenerator** class that:
- Loads images and labels from directory paths
- Generates batches with configurable batch size
- Supports resizing, shuffling, mirroring, and rotation (90°, 180°, 270°)
- Ensures proper epoch tracking
- Provides visualization of batches with class names

The implementation follows the unit test requirements provided in *NumpyTests.py*.

## ✦ Technologies Used
- Python 3
- NumPy
- Matplotlib
- scikit-image (for resizing)
- JSON (for label handling)

This project serves as a warm-up for future deep learning exercises by strengthening skills in NumPy, data preprocessing, and synthetic image creation.
