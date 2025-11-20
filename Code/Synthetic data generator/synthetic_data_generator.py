import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

CLASSES = [i for i in range(0,46) if i not in [17, 22, 14, 43, 44, 13, 45]]

TRIANGLE = [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 43]
CIRCLE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45]
DIAMOND = [12]
STOP = [14]

TRAIN_IMAGES_PER_CLASS = pd.DataFrame(data=[0] * 46,
                                      index=[i for i in range(0,46)],
                                columns=["Number of images"])
TEST_IMAGES_PER_CLASS = pd.DataFrame(data=[0] * 46,
                                     index=[i for i in range(0,46)],
                                columns=["Number of images"])
VAL_IMAGES_PER_CLASS = pd.DataFrame(data=[0] * 46,
                                    index=[i for i in range(0,46)],
                                columns=["Number of images"])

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
        self.yolo_to_pixel_bbox()
        new_height = self.__full_bbox[4] - self.__full_bbox[2]
        new_width = self.__full_bbox[3] - self.__full_bbox[1]
        cropped_image = cv2.resize(cropped_image, (new_width, new_height))
        return cropped_image

    # def paste(self, cropped_image):
    #     """Paste the cropped image over the full image"""
    #     top_left_x, top_left_y, bottom_right_x, bottom_right_y = self.__full_bbox[1], self.__full_bbox[2], self.__full_bbox[3], self.__full_bbox[4],
    #     synthetic_image = self.__full_image.copy()
    #     synthetic_image[top_left_y:bottom_right_y, top_left_x:bottom_right_x] = cropped_image
    #     return synthetic_image

    def paste(self, cropped_resized):
        """Paste cropped image on full image with realistic smooth edges."""

        cls, x1, y1, x2, y2 = self.__full_bbox
        synth = self.__full_image.copy()

        # ============================================================
        # 1) APPLY REALISM TRANSFORMS *BEFORE* MASK CREATION
        # ============================================================

        # --- (A) Brightness & Contrast ---
        alpha = np.random.uniform(0.85, 1.15)   # contrast
        beta  = np.random.uniform(-25, 25)      # brightness
        cropped_resized = cv2.convertScaleAbs(cropped_resized, alpha=alpha, beta=beta)

        # --- (B) Gamma Correction ---
        gamma = np.random.uniform(0.7, 1.5)
        inv = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv * 255 for i in np.arange(256)]).astype("uint8")
        cropped_resized = cv2.LUT(cropped_resized, table)

        # --- (C) Light Gaussian Noise ---
        noise = np.random.normal(0, 3, cropped_resized.shape).astype(np.int16)
        cropped_resized = np.clip(cropped_resized.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # ============================================================
        # 2) CREATE MASK *AFTER* ALL COLOR ADJUSTMENTS
        # ============================================================

        roi = synth[y1:y2, x1:x2]

        # Mask: detect where object exists
        gray_sign = cv2.cvtColor(cropped_resized, cv2.COLOR_BGR2GRAY)
        mask = (gray_sign > 10).astype(np.uint8) * 255   # better realism

        # ============================================================
        # 3) SMOOTH MASK EDGES
        # ============================================================
        mask = cv2.GaussianBlur(mask, (21, 21), 0)   # <--- Best smoothing

        # Normalize
        mask_f = mask.astype(np.float32) / 255.0
        mask_3 = np.dstack([mask_f, mask_f, mask_f])

        # For blending
        cropped_f = cropped_resized.astype(np.float32)

        # ============================================================
        # 4) BLEND SIGN WITH BACKGROUND
        # ============================================================
        blended_roi = roi * (1 - mask_3) + cropped_f * mask_3

        synth[y1:y2, x1:x2] = blended_roi.astype(np.uint8)
        return synth


def existing_images_counter(labels_path):
    for folder in ["train", "test", "val"]:
        bbox_files = os.listdir(labels_path + folder)
        for txt_file in bbox_files:
            file_path = labels_path + folder + f"/{txt_file}"
            with open(file_path, "r") as file:
                content = file.readlines()
            for line in content:
                class_label = int(line.split()[0])
                if folder == "train":
                    TRAIN_IMAGES_PER_CLASS.loc[class_label] += 1
                elif folder == "test":
                    TEST_IMAGES_PER_CLASS.loc[class_label] += 1
                else:
                    VAL_IMAGES_PER_CLASS.loc[class_label] += 1

def read_bbox(bbox_path):
    with open(bbox_path, "r") as file:
        if (len(file.readlines()) > 1) or (len(file.read().split()) > 5):
            return True
        file.seek(0)
        bbox = tuple(map(float, file.read().split()))
        print(f"{bbox= }")
        A()
    return bbox

def generate(data_split, images_number):
    """"""
    for class_label in CLASSES:
        cropped_image_path = f"{os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.abspath(__file__))))}/Data/data whitout augmentation/Meta/{class_label}.png"
        cropped_image = cv2.imread(cropped_image_path)
        cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
        for i in range(images_number):
            full_images_path = f"{os.path.dirname(
                os.path.dirname(
                os.path.dirname(
                os.path.abspath(__file__))))}/Data/New synthetic data/images/{data_split}"
            full_bbox_path = f"{os.path.dirname(
                os.path.dirname(
                os.path.dirname(
                os.path.abspath(__file__))))}/Data/New synthetic data/labels/{data_split}"
            
            full_images_list = os.listdir(full_images_path)
            full_bbox_list = os.listdir(full_bbox_path)

            random_index = np.random.randint(0, len(full_images_list) - 1)
            print(f"{full_images_list[random_index]= }")
            A()
            print(f"{full_bbox_list[random_index]= }")
            A()

            full_image = cv2.imread(f"{full_images_path}/{full_images_list[random_index]}")
            full_bbox = read_bbox(f"{full_bbox_path}/{full_bbox_list[random_index]}")
            if full_bbox == True:
                continue
            elif (class_label in TRIANGLE) and  not (int(full_bbox[0]) in TRIANGLE):
                continue
            elif (class_label in CIRCLE) and  not (int(full_bbox[0]) in CIRCLE):
                continue
            generator = SyntheticImageGenerator(full_image, full_bbox)
            cropped_image = generator.cropped_image_resize(cropped_image)
            new_image = generator.paste(cropped_image)
            plt.imshow(new_image)
            plt.show()
            break
        break







def A():
    print("=" * 122)


A()



generate("train", 5)

labels_path = f"{os.path.dirname(
    os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
    ))}/Data/Jordanian data/labels/"

# existing_images_counter(labels_path)
# print(TRAIN_IMAGES_PER_CLASS)
# A()
# print(TEST_IMAGES_PER_CLASS)
# A()
# print(VAL_IMAGES_PER_CLASS)
# A()

