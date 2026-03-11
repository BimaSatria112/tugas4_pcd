import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure
from skimage.measure import shannon_entropy
import pandas as pd

# ==============================
# LOAD IMAGE
# ==============================

img_under = cv2.imread("underexposed.jpg",0)
img_over = cv2.imread("overexposed.jpg",0)
img_uneven = cv2.imread("uneven_illumination.jpg",0)

images = {
    "Underexposed": img_under,
    "Overexposed": img_over,
    "Uneven Illumination": img_uneven
}

# ==============================
# POINT PROCESSING
# ==============================

def negative(img):
    return 255 - img

def log_transform(img):
    c = 255 / np.log(1 + np.max(img))
    log = c * np.log(1 + img)
    return np.array(log, dtype=np.uint8)

def gamma_transform(img, gamma):
    return np.array(255*(img/255)**gamma, dtype='uint8')

# ==============================
# HISTOGRAM BASED
# ==============================

def contrast_stretch_manual(img):
    r_min = np.min(img)
    r_max = np.max(img)
    stretched = (img - r_min) * (255/(r_max - r_min))
    return stretched.astype(np.uint8)

def contrast_stretch_auto(img):
    p2,p98 = np.percentile(img,(2,98))
    return exposure.rescale_intensity(img,in_range=(p2,p98))

def hist_equalization(img):
    return cv2.equalizeHist(img)

def clahe(img):
    c = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    return c.apply(img)

# ==============================
# METRICS
# ==============================

def contrast_ratio(img):
    return np.max(img) - np.min(img)

def entropy(img):
    return shannon_entropy(img)

# ==============================
# PROCESS
# ==============================

for name,img in images.items():

    print("\n==============================")
    print("PROCESSING :",name)
    print("==============================")

    results = {}

    results["Original"] = img
    results["Negative"] = negative(img)
    results["Log"] = log_transform(img)

    results["Gamma 0.5"] = gamma_transform(img,0.5)
    results["Gamma 1.5"] = gamma_transform(img,1.5)
    results["Gamma 2.5"] = gamma_transform(img,2.5)

    results["Stretch Manual"] = contrast_stretch_manual(img)
    results["Stretch Auto"] = contrast_stretch_auto(img)

    results["Histogram Equalization"] = hist_equalization(img)
    results["CLAHE"] = clahe(img)

    # ==============================
    # VISUAL INSPECTION
    # ==============================

    plt.figure(figsize=(16,8))

    for i,(title,image) in enumerate(results.items()):
        plt.subplot(2,5,i+1)
        plt.imshow(image,cmap='gray')
        plt.title(title)
        plt.axis("off")

    plt.suptitle(name)
    plt.show()

    # ==============================
    # HISTOGRAM
    # ==============================

    plt.figure(figsize=(12,8))

    for i,(title,image) in enumerate(results.items()):
        plt.subplot(2,5,i+1)
        plt.hist(image.ravel(),256,[0,256])
        plt.title(title)

    plt.suptitle("Histogram Comparison - "+name)
    plt.show()

    # ==============================
    # METRIC TABLE
    # ==============================

    data = []

    for title,image in results.items():
        data.append([
            title,
            contrast_ratio(image),
            entropy(image)
        ])

    df = pd.DataFrame(data,columns=[
        "Method",
        "Contrast Ratio",
        "Entropy"
    ])

    print("\nMetric Comparison")
    print(df)

    # ==============================
    # BAR GRAPH METRIC
    # ==============================

    plt.figure(figsize=(10,5))
    plt.bar(df["Method"],df["Entropy"])
    plt.xticks(rotation=45)
    plt.title("Entropy Comparison - "+name)
    plt.show()

    plt.figure(figsize=(10,5))
    plt.bar(df["Method"],df["Contrast Ratio"])
    plt.xticks(rotation=45)
    plt.title("Contrast Ratio Comparison - "+name)
    plt.show()