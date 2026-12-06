
from pathlib import Path
import random
import shutil
import numpy as np
from PIL import Image
from tensorflow.keras.datasets import cifar10

# 1. CHANGE THIS TO YOUR EXTRACTED KAGGLE CAT FOLDER
CAT_SOURCE = Path(
    r"C:\Users\Monish\Downloads\cat_dataset"
)

# 2. Project folders
BASE = Path("dataset")
IMAGE_SIZE = (64, 64)
MAX_PER_CLASS = 2000

random.seed(42)
np.random.seed(42)

# 3. Find Kaggle cat images
extensions = {".jpg", ".jpeg", ".png"}
cat_files = [
    p for p in CAT_SOURCE.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

if not cat_files:
    raise FileNotFoundError(
        "No cat images found. Check the CAT_SOURCE folder path."
    )

random.shuffle(cat_files)

# 4. Load CIFAR-10
print("Loading CIFAR-10 dataset...")
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# CIFAR-10 label 3 = cat.
# All other labels are non-cat.
x_all = np.concatenate([x_train, x_test])
y_all = np.concatenate([y_train, y_test]).flatten()

not_cat_images = x_all[y_all != 3]

# 5. Balance the two classes
count = min(
    MAX_PER_CLASS,
    len(cat_files),
    len(not_cat_images)
)

print("Cat images selected:", count)
print("Non-cat images selected:", count)

cat_files = random.sample(cat_files, count)
not_cat_indices = np.random.choice(
    len(not_cat_images), count, replace=False
)

not_cat_images = not_cat_images[not_cat_indices]

# 6. Create clean output folders
if BASE.exists():
    shutil.rmtree(BASE)

for split in ["train", "test"]:
    for category in ["cat", "not_cat"]:
        (BASE / split / category).mkdir(
            parents=True, exist_ok=True
        )

# 7. Save images: 80% training, 20% testing
def save_images(images, category):
    indices = list(range(len(images)))
    random.shuffle(indices)

    split_point = int(0.8 * len(indices))

    groups = {
        "train": indices[:split_point],
        "test": indices[split_point:]
    }

    for split, selected in groups.items():
        folder = BASE / split / category

        for number, index in enumerate(selected):
            if category == "cat":
                image = Image.open(images[index]).convert("RGB")
            else:
                image = Image.fromarray(images[index]).convert("RGB")

            image = image.resize(IMAGE_SIZE)

            image.save(folder / f"{category}_{number}.jpg")

    print(category, "images saved successfully")


save_images(cat_files, "cat")
save_images(not_cat_images, "not_cat")

print("\nDATASET PREPARATION COMPLETED!")

for split in ["train", "test"]:
    for category in ["cat", "not_cat"]:
        folder = BASE / split / category
        print(split, category, ":", len(list(folder.glob("*.jpg"))))

print("\nCatVision dataset is ready!")
