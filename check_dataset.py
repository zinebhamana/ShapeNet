
import os

# CHANGE THIS PATH TO YOUR EXTRACTED DATASET
DATASET_PATH = r"C:\Users\zineb\Downloads\ShapeNet\shapenetcore_partanno_segmentation_benchmark_v0_normal"

print("Checking ShapeNetPart dataset...\n")

if not os.path.exists(DATASET_PATH):
    print("ERROR: Dataset path does not exist!")
else:
    print("Dataset found!")

    for root, dirs, files in os.walk(DATASET_PATH):

        level = root.replace(
            DATASET_PATH, ""
        ).count(os.sep)

        if level > 3:
            dirs[:] = []
            continue

        indent = "    " * level

        print(f"{indent}{os.path.basename(root)}/")

        for file in files[:5]:
            print(f"{indent}    {file}")
