import cv2
import os
import numpy as np
import matplotlib.pyplot as plt


class SyntheticImageGenerator:
    def __init__(self, full_image, full_bbox):
        self.__full_image = cv2.cvtColor(full_image, cv2.COLOR_BGR2RGB)
        self.__full_bbox = (
            full_bbox  # (class_label, n_x_center, n_y_center, n_b_width, n_b_hieght)
        )

    def yolo_to_pixel_bbox(self):
        """Converts the YOLO bbox to pixel bbox"""
        # n: Normalized
        # o: Original
        # b: Box
        class_label, n_x_center, n_y_center, n_b_width, n_b_height = self.__full_bbox
        image_height, image_width, _ = self.__full_image.shape

        o_x_center = n_x_center * image_width
        o_y_center = n_y_center * image_height
        o_b_width = n_b_width * image_width
        o_b_height = n_b_height * image_height

        top_left_x = o_x_center - (o_b_width / 2)
        top_left_y = o_y_center - (o_b_height / 2)
        bottom_right_x = o_x_center + (o_b_width / 2)
        bottom_right_y = o_y_center + (o_b_height / 2)

        self.__full_bbox = (
            class_label,
            int(top_left_x),
            int(top_left_y),
            int(bottom_right_x),
            int(bottom_right_y),
        )

    def cropped_image_resize(self, cropped_image):
        """Resizes the cropped image to fit the boundary box of the sign in the full image"""
        full_image_size = self.__full_image.shape
        self.yolo_to_pixel_bbox()
        new_height = self.__full_bbox[4] - self.__full_bbox[2]
        new_width = self.__full_bbox[3] - self.__full_bbox[1]
        print((new_height, new_width))
        A()
        cropped_image = cv2.resize(cropped_image, (new_width, new_height))
        return cropped_image

    def paste_with_mask(self, cropped_resized):
        """Paste cropped image on full image with smooth edges."""
        cls, x1, y1, x2, y2 = self.__full_bbox

        synth = self.__full_image.copy()

        # Region of interest in the full image
        roi = synth[y1:y2, x1:x2]

        # --- CREATE MASK (1 = object, 0 = background) ---
        # Mask is true where pixel > 0 (non-black)
        mask = np.any(cropped_resized > 0, axis=2).astype(np.uint8) * 255

        # --- SMOOTH THE MASK ---
        # Gaussian blur smooths the edges of the pasted sign
        mask = cv2.GaussianBlur(mask, (15, 15), 0)

        # Normalize mask to range [0,1]
        mask_f = mask.astype(np.float32) / 255.0
        mask_3 = np.dstack([mask_f, mask_f, mask_f])

        # Convert cropped image to float
        cropped_f = cropped_resized.astype(np.float32)

        # --- SMOOTH COMPOSITING ---
        blended_roi = roi * (1 - mask_3) + cropped_f * mask_3

        synth[y1:y2, x1:x2] = blended_roi.astype(np.uint8)
        return synth

    # def paste(self, cropped_image):
    #     """Paste the cropped image over the full image"""
    #     top_left_x, top_left_y, bottom_right_x, bottom_right_y = self.__full_bbox[1], self.__full_bbox[2], self.__full_bbox[3], self.__full_bbox[4],
    #     synthetic_image = self.__full_image.copy()
    #     synthetic_image[top_left_y:bottom_right_y, top_left_x:bottom_right_x] = cropped_image
    #     return synthetic_image


def A():
    print("=" * 125)


A()

# Load the image and CNN model:
cropped_image = cv2.imread("Synthetic data generator/38.png")
cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
full_image = cv2.imread("Synthetic data generator/Ag0.png")

with open("Synthetic data generator/Ag0.txt", "r") as file:
    bbox = tuple(map(float, file.read().split()))

sig = SyntheticImageGenerator(full_image, bbox)
ci = sig.cropped_image_resize(cropped_image)
new_img = sig.paste_with_mask(ci)
plt.imshow(new_img)
plt.show()
