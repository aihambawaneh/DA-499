import os


def convert_class_label(labels_path):
    for data_split in os.listdir(labels_path):
        split_dir_path = os.path.join(labels_path, f"{data_split}/")
        for txt_file in os.listdir(split_dir_path):
            path = os.path.join(split_dir_path, txt_file)

            with open(path, "r") as file:
                lines = file.readlines()

            new_lines = []
            for line in lines:
                parts = line.split()
                parts[0] = "0"
                new_lines.append(" ".join(parts) + "\n")

            with open(path, "w") as file:
                file.writelines(new_lines)

def A():
    print("=" * 136)
A()

labels_path = f"{os.path.dirname(
    os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
    ))}/Data/Jordanian dataset/labels/"

convert_class_label(labels_path)



