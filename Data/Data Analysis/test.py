import re

with open("name of classes.txt", "r") as file:
    lines = file.readlines()

with open("results.txt", "w") as file:
    for line in lines:
        try:
            line = re.findall(":\s+[\w(/).\s]+", line)
            line = line[0].strip(": ")
            print(line, end="")
            file.write(line)
        except IndexError:
            continue


