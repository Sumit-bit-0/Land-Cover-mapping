import os

valid_dir = "Data Set/valid"

for file in os.listdir(valid_dir):
    if "_sat" in file:
        mask = file.replace("_sat.jpg", "_mask.png")
        if not os.path.exists(os.path.join(valid_dir, mask)):
            print("Missing mask:", file)