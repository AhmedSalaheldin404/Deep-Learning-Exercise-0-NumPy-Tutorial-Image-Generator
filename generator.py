import os.path
import json
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
import random

class ImageGenerator:
    def __init__(self, file_path, label_path, batch_size, image_size,
                 rotation=False, mirroring=False, shuffle=False):
        self.file_path = file_path
        self.label_path = label_path
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle

        # Load labels
        with open(self.label_path, 'r') as f:
            self.labels_dict = json.load(f)

        # Sort image names numerically
        self.image_names = sorted(self.labels_dict.keys(), key=lambda x: int(x))
        self.num_images = len(self.image_names)

        # Initialize indices and tracking variables
        self.indices = np.arange(self.num_images)
        self.current_index = 0
        self.epoch = 0
        
        # Shuffle 
        if self.shuffle:
            np.random.shuffle(self.indices)

        # Class names dictionary
        self.class_dict = {
            0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer',
            5: 'dog', 6: 'frog', 7: 'horse', 8: 'ship', 9: 'truck'
        }
#generate next batch of images and labels
    def next(self):
        images = []
        labels = []

        for i in range(self.batch_size):
            # Check 
            if self.current_index >= self.num_images:
                self.current_index = 0
                self.epoch += 1
                if self.shuffle:
                    np.random.shuffle(self.indices)

            # Get current image index and data
            idx = self.indices[self.current_index]
            img_name = self.image_names[idx]
            label = self.labels_dict[img_name]

            # Load and process image
            img_path = os.path.join(self.file_path, f"{img_name}.npy")
            image = np.load(img_path)
            
            # Resize image
            image = resize(image, self.image_size, anti_aliasing=True)
            
            # Apply augmentations
            image = self.augment(image)
            
            # Ensure correct datatype and range
            images.append(image.astype(np.float32))
            labels.append(int(label))
            
            self.current_index += 1

        return np.array(images), np.array(labels)

    def augment(self, img):
        # horizontal flip
        if self.mirroring and random.random() < 0.5:
            img = np.fliplr(img)
            
        # Apply rotation
        if self.rotation:
            k = random.choice([1, 2, 3])  # 90°, 180°, or 270° rotations
            img = np.rot90(img, k)
            
        return img

    def current_epoch(self):
        return self.epoch

    def class_name(self, x):
        return self.class_dict.get(x, "Unknown")

    def show(self):
        images, labels = self.next()
        
        batch_size = len(images)
        cols = int(np.ceil(np.sqrt(batch_size)))
        rows = int(np.ceil(batch_size / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for i in range(batch_size):
            # Ensure image data is in correct range for display
            display_img = np.clip(images[i], 0, 1)
            axes[i].imshow(display_img)
            axes[i].set_title(self.class_name(labels[i]))
            axes[i].axis('off')
            
        # Hide unused subplots
        for j in range(batch_size, len(axes)):
            axes[j].axis('off')
            
        plt.tight_layout()
        plt.show()