import cv2
import numpy as np


mask_path = "Data Set/train/119_mask.png"

mask = cv2.imread(mask_path, 0)
mask = convert_mask(mask)

print("Unique values in mask:")
print(np.unique(mask))

def convert_mask(mask):
    new_mask = np.zeros_like(mask)

    new_mask[mask == 29] = 0
    new_mask[mask == 105] = 1
    new_mask[mask == 178] = 2
    new_mask[mask == 225] = 3

    return new_mask