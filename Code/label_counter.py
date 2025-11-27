import os
import pandas as pd

TRAIN_IMAGES_PER_CLASS = pd.DataFrame(data=[0] * 46,
                                      index=[i for i in range(0,46)],
                                columns=["Number of images"])
TEST_IMAGES_PER_CLASS = pd.DataFrame(data=[0] * 46,
                                     index=[i for i in range(0,46)],
                                columns=["Number of images"])
VAL_IMAGES_PER_CLASS = pd.DataFrame(data=[0] * 46,
                                    index=[i for i in range(0,46)],
                                columns=["Number of images"])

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

def A():
    print("=" * 136)


A()

labels_path = f"{os.path.dirname(
    os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
    ))}/Jordanian dataset/labels/"

existing_images_counter(labels_path)
print(f"Train:\n{TRAIN_IMAGES_PER_CLASS}")
A()
print(f"Test:\n{TEST_IMAGES_PER_CLASS}")
A()
print(f"Val:\n{VAL_IMAGES_PER_CLASS}")
A()


