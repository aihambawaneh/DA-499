import os


def A():
    print("=" * 136)


A()


def change_label_value(line, last_line):
    line = line.split()
    if line[0] == "0":
        line[0] = "17"
    elif line[0] == "1":
        line[0] = "22"
    elif line[0] == "2":
        line[0] = "14"
    elif line[0] == "3":
        line[0] = "43"
    elif line[0] == "4":
        line[0] = "44"
    elif line[0] == "5":
        line[0] = "13"
    else:
        line[0] = "45"
    line = " ".join(line)
    if not last_line:
        line += "\n"
    return line


def convert_class_label(labels_path):
    for folder in ["train", "test", "val"]:
        bbox_files = os.listdir(labels_path + folder)
        for txt_file in bbox_files:
            file_path = labels_path + folder + f"/{txt_file}"
            with open(file_path, "r") as file:
                content = file.readlines()
            for i, line in enumerate(content):
                line = change_label_value(line, line == content[-1])
                content[i] = line
            with open(file_path, "w") as file:
                file.writelines(content)


labels_path = f"{
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
}/Jordanian dataset/labels/"

# convert_class_label(labels_path)
