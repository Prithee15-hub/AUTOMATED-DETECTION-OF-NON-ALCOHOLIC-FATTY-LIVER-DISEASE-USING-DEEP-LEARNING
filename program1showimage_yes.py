import cv2
import os
from matplotlib import pyplot as plt

# ✅ 1. List folders inside ./dataset
paths = os.listdir('./dataset')
print("Folders found:", paths)

# ✅ 2. Make sure we don't go out of bounds
leng = min(5, len(paths))  # Use 5 or less if fewer folders exist

# ✅ 3. Loop over folders
for i in range(leng):
    folder = paths[i]

    # ✅ Build image paths
    img1_path = os.path.join('./dataset', folder, '1.jpg')
    img2_path = os.path.join('./dataset', folder, '2.jpg')
    img3_path = os.path.join('./dataset', folder, '3.jpg')
    img4_path = os.path.join('./dataset', folder, '4.jpg')

    # ✅ Read images safely
    Image1 = cv2.imread(img1_path)
    Image2 = cv2.imread(img2_path)
    Image3 = cv2.imread(img3_path)
    Image4 = cv2.imread(img4_path)

    # ✅ Warn if any image is missing
    if Image1 is None or Image2 is None or Image3 is None or Image4 is None:
        print(f"❌ One or more images missing in folder: {folder}")
        continue

    # ✅ OpenCV loads BGR; convert to RGB for matplotlib
    Image1 = cv2.cvtColor(Image1, cv2.COLOR_BGR2RGB)
    Image2 = cv2.cvtColor(Image2, cv2.COLOR_BGR2RGB)
    Image3 = cv2.cvtColor(Image3, cv2.COLOR_BGR2RGB)
    Image4 = cv2.cvtColor(Image4, cv2.COLOR_BGR2RGB)

    # ✅ Plot
    rows, columns = 2, 2
    fig = plt.figure(figsize=(6, 6))

    fig.add_subplot(rows, columns, 1)
    plt.imshow(Image1)
    plt.axis('off')
    plt.title(f"{folder}: First")

    fig.add_subplot(rows, columns, 2)
    plt.imshow(Image2)
    plt.axis('off')
    plt.title("Second")

    fig.add_subplot(rows, columns, 3)
    plt.imshow(Image3)
    plt.axis('off')
    plt.title("Third")

    fig.add_subplot(rows, columns, 4)
    plt.imshow(Image4)
    plt.axis('off')
    plt.title("Fourth")

    plt.show()