import os

valid_dir = "Data Set/valid"

files = os.listdir(valid_dir)

removed = 0

for file in files:
    if "_sat" in file:
        mask_name = file.replace("_sat.jpg", "_mask.png")
        mask_path = os.path.join(valid_dir, mask_name)

        if not os.path.exists(mask_path):
            img_path = os.path.join(valid_dir, file)
            os.remove(img_path)
            print(f"Deleted: {file}")
            removed += 1

print(f"\nTotal removed: {removed}")