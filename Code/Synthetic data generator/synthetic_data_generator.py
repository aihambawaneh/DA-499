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

    def paste(self, sign_bgr):
        cls, x1, y1, x2, y2 = self.__full_bbox
        synth = self.__full_image.copy()

        roi = synth[y1:y2, x1:x2].astype(np.float32)
        sign = sign_bgr.astype(np.float32)

        # ------------------------------------------------------------
        # 1) PERFECT MASK: non-black pixels ONLY
        # ------------------------------------------------------------
        black = np.all(sign_bgr < 5, axis=2)     # True = background
        hard_mask = (~black).astype(np.uint8) * 255

        # Feather edges lightly (ONLY edges)
        soft_mask = cv2.GaussianBlur(hard_mask, (13,13), 0)

        # Ensure center is fully opaque
        combined_mask = np.maximum(hard_mask, soft_mask)

        mask = combined_mask.astype(np.float32) / 255.0
        mask_3 = np.dstack([mask, mask, mask])

        # ------------------------------------------------------------
        # 2) Lighting match
        # ------------------------------------------------------------
        bg_mean = roi.mean()
        sign_mean = sign.mean()
        if sign_mean > 0:
            sign *= (bg_mean / sign_mean)

        # ------------------------------------------------------------
        # 3) Clean alpha composite
        # ------------------------------------------------------------
        blended = roi * (1 - mask_3) + sign * mask_3

        synth[y1:y2, x1:x2] = blended.astype(np.uint8)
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
                os.path.dirname(
                os.path.abspath(__file__)))))}/Jordanian dataset/images/{data_split}"
            full_bbox_path = f"{os.path.dirname(
                os.path.dirname(
                os.path.dirname(
                os.path.dirname(
                os.path.abspath(__file__)))))}/Jordanian dataset/labels/{data_split}"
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
    print("=" * 136)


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

