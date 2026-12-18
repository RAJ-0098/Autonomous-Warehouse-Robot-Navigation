
"""
AUTONOMOUS WAREHOUSE ROBOT
PHASE 3: COMPUTER VISION + SKU CLASSIFICATION

Technologies:
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

Dataset:
- 240 synthetic samples
- 3 SKU classes
- Decision Tree max_depth=3
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

SKU_NAMES = {
    0: "Fragile Box",
    1: "Standard Parcel",
    2: "Heavy Crate"
}

SKU_COLORS = {
    "yellow": (0, 220, 255),   # BGR
    "blue": (220, 80, 20),     # BGR
    "red": (20, 20, 220)       # BGR
}

FEATURE_NAMES = [
    "Mean Hue",
    "Mean Saturation",
    "Mean Value",
    "Area Ratio",
    "Aspect Ratio"
]


# ==========================================================
# 2. SYNTHETIC WAREHOUSE CAMERA
# ==========================================================

def generate_camera_frame():

    """
    Generate a simulated warehouse camera frame
    containing three different SKU packages.
    """

    frame = np.zeros(
        (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        dtype=np.uint8
    )

    # Warehouse background
    frame[:] = (35, 35, 35)

    # Yellow / Fragile package
    cv2.rectangle(
        frame,
        (65, 150),
        (185, 245),
        SKU_COLORS["yellow"],
        -1
    )

    # Blue / Standard package
    cv2.rectangle(
        frame,
        (260, 150),
        (380, 245),
        SKU_COLORS["blue"],
        -1
    )

    # Red / Heavy package
    cv2.rectangle(
        frame,
        (455, 150),
        (575, 245),
        SKU_COLORS["red"],
        -1
    )

    # Package borders
    cv2.rectangle(frame, (65, 150), (185, 245),
                  (255, 255, 255), 2)

    cv2.rectangle(frame, (260, 150), (380, 245),
                  (255, 255, 255), 2)

    cv2.rectangle(frame, (455, 150), (575, 245),
                  (255, 255, 255), 2)

    return frame


# ==========================================================
# 3. HSV COLOR SEGMENTATION
# ==========================================================

def get_color_masks(frame):

    """
    Convert BGR to HSV and identify three
    different package colours.
    """

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # Yellow package mask
    lower_yellow = np.array([18, 80, 80])
    upper_yellow = np.array([38, 255, 255])

    yellow_mask = cv2.inRange(
        hsv,
        lower_yellow,
        upper_yellow
    )

    # Blue package mask
    lower_blue = np.array([95, 70, 50])
    upper_blue = np.array([130, 255, 255])

    blue_mask = cv2.inRange(
        hsv,
        lower_blue,
        upper_blue
    )

    # Red package mask
    lower_red_1 = np.array([0, 90, 70])
    upper_red_1 = np.array([10, 255, 255])

    lower_red_2 = np.array([170, 90, 70])
    upper_red_2 = np.array([179, 255, 255])

    red_mask_1 = cv2.inRange(
        hsv,
        lower_red_1,
        upper_red_1
    )

    red_mask_2 = cv2.inRange(
        hsv,
        lower_red_2,
        upper_red_2
    )

    red_mask = cv2.bitwise_or(
        red_mask_1,
        red_mask_2
    )

    return hsv, {
        "yellow": yellow_mask,
        "blue": blue_mask,
        "red": red_mask
    }


# ==========================================================
# 4. MORPHOLOGICAL FILTERING
# ==========================================================

def clean_mask(mask):

    """
    Remove noise using morphological opening
    and close small gaps using morphological closing.
    """

    kernel = np.ones(
        (5, 5),
        dtype=np.uint8
    )

    opened = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel
    )

    return closed


# ==========================================================
# 5. FEATURE EXTRACTION
# ==========================================================

def extract_features(hsv, mask, contour):

    """
    Extract five numerical features from
    the detected package.
    """

    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return None

    # Package centroid
    cx = int(
        moments["m10"] / moments["m00"]
    )

    cy = int(
        moments["m01"] / moments["m00"]
    )

    x, y, w, h = cv2.boundingRect(contour)

    roi_hsv = hsv[y:y+h, x:x+w]
    roi_mask = mask[y:y+h, x:x+w]

    # Only use detected package pixels
    pixels = roi_hsv[roi_mask > 0]

    if len(pixels) == 0:
        return None

    mean_h, mean_s, mean_v = np.mean(
        pixels,
        axis=0
    )

    area_ratio = (
        cv2.contourArea(contour)
        / (IMAGE_WIDTH * IMAGE_HEIGHT)
    )

    aspect_ratio = w / float(h)

    features = np.array([
        mean_h,
        mean_s,
        mean_v,
        area_ratio,
        aspect_ratio
    ], dtype=float)

    return features, (cx, cy), (x, y, w, h)


# ==========================================================
# 6. GENERATE 240-SAMPLE SKU DATASET
# ==========================================================

def generate_sku_dataset():

    """
    Generate 240 synthetic training/testing samples.

    80 samples per class.

    Features:
    Hue, Saturation, Value, Area Ratio, Aspect Ratio.
    """

    rng = np.random.default_rng(42)

    X = []
    y = []

    # Class feature distributions

    # More realistic HSV distributions
    # Label, Hue, Saturation, Value, Aspect Ratio, Hue Variation

    class_parameters = [
        (0, 27, 190, 210, 1.15, 4.0),  # Yellow
        (1, 110, 180, 190, 1.00, 5.0), # Blue
        (2, 2, 200, 170, 0.85, 3.0)    # Red
    ]

    for label, hue, saturation, value, aspect, hue_std in (
        class_parameters
    ):

        for _ in range(80):

            h = np.clip(
                rng.normal(hue, hue_std),
                0,
                179
            )

            s = np.clip(
                rng.normal(saturation, 28),
                50,
                255
            )

            v = np.clip(
                rng.normal(value, 30),
                50,
                255
            )

            area = np.clip(
                rng.normal(0.04, 0.012),
                0.005,
                0.12
            )

            ar = np.clip(
                rng.normal(aspect, 0.22),
                0.4,
                2.0
            )

            X.append([h, s, v, area, ar])
            y.append(label)


    return np.array(X), np.array(y)


# ==========================================================
# 7. TRAIN DECISION TREE CLASSIFIER
# ==========================================================

def train_classifier():

    X, y = generate_sku_dataset()

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    print("\n========== SKU CLASSIFIER RESULTS ==========")

    print(f"Total samples : {len(X)}")
    print(f"Training data : {len(X_train)}")
    print(f"Testing data  : {len(X_test)}")

    print(f"\nAccuracy      : {accuracy * 100:.2f}%")
    print(f"Macro F1      : {macro_f1:.3f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=[
                "Fragile Box",
                "Standard Parcel",
                "Heavy Crate"
            ],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    print("============================================\n")

    return model, matrix, accuracy, macro_f1


# ==========================================================
# 8. 3D CENTROID BACK-PROJECTION
# ==========================================================

def back_project_3d(
    u,
    v,
    depth,
    fx=600,
    fy=600,
    cx=IMAGE_WIDTH / 2,
    cy=IMAGE_HEIGHT / 2
):

    """
    Convert image centroid into camera-frame 3D position.

    Depth is supplied by the simulation.
    """

    X = (u - cx) * depth / fx

    Y = (v - cy) * depth / fy

    Z = depth

    return X, Y, Z


# ==========================================================
# 9. DETECT AND CLASSIFY PACKAGES
# ==========================================================

def detect_packages(frame, model):

    hsv, masks = get_color_masks(frame)

    results = []

    for color_name, raw_mask in masks.items():

        mask = clean_mask(raw_mask)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            # Ignore tiny noise
            if area < 500:
                continue

            extracted = extract_features(
                hsv,
                mask,
                contour
            )

            if extracted is None:
                continue

            features, centroid, bbox = extracted

            # Decision Tree prediction
            prediction = int(
                model.predict(
                    features.reshape(1, -1)
                )[0]
            )

            package_name = SKU_NAMES[prediction]

            u, v = centroid

            # Simulated depth measurement
            depth = 1.5

            X, Y, Z = back_project_3d(
                u,
                v,
                depth
            )

            results.append({
                "color": color_name,
                "class": package_name,
                "centroid": centroid,
                "bbox": bbox,
                "position_3d": (X, Y, Z),
                "features": features
            })

    return results, masks


# ==========================================================
# 10. VISUALIZE DETECTION RESULTS
# ==========================================================

def visualize_results(frame, results, masks):

    output = frame.copy()

    for item in results:

        x, y, w, h = item["bbox"]

        cx, cy = item["centroid"]

        label = item["class"]

        X, Y, Z = item["position_3d"]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.circle(
            output,
            (cx, cy),
            5,
            (255, 255, 255),
            -1
        )

        cv2.putText(
            output,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        print(f"Package: {label}")
        print(f"Pixel centroid: ({cx}, {cy})")

        print(
            f"3D position: X={X:.3f}m, "
            f"Y={Y:.3f}m, Z={Z:.3f}m\n"
        )

    # Plot camera and masks
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8)
    )

    axes[0, 0].imshow(
        cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    )

    axes[0, 0].set_title("Detected SKU Packages")

    axes[0, 1].imshow(
        masks["yellow"],
        cmap="gray"
    )

    axes[0, 1].set_title("Yellow HSV Mask")

    axes[1, 0].imshow(
        masks["blue"],
        cmap="gray"
    )

    axes[1, 0].set_title("Blue HSV Mask")

    axes[1, 1].imshow(
        masks["red"],
        cmap="gray"
    )

    axes[1, 1].set_title("Red HSV Mask")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# ==========================================================
# 11. CONFUSION MATRIX VISUALIZATION
# ==========================================================

def plot_confusion_matrix(matrix):

    plt.figure(figsize=(7, 6))

    plt.imshow(
        matrix,
        cmap="Blues"
    )

    plt.title("SKU Classification Confusion Matrix")

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    labels = [
        "Fragile",
        "Standard",
        "Heavy"
    ]

    plt.xticks(
        range(3),
        labels,
        rotation=15
    )

    plt.yticks(
        range(3),
        labels
    )

    for i in range(3):

        for j in range(3):

            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=12
            )

    plt.colorbar()
    plt.tight_layout()
    plt.show()


# ==========================================================
# 12. MAIN PHASE 3 EXECUTION
# ==========================================================

def run_phase3():

    print("\n")
    print("=" * 55)

    print(" AUTONOMOUS WAREHOUSE ROBOT - PHASE 3")
    print(" COMPUTER VISION + SKU CLASSIFICATION")

    print("=" * 55)

    # Step 1: Train classifier
    model, matrix, accuracy, macro_f1 = (
        train_classifier()
    )

    # Step 2: Generate camera frame
    frame = generate_camera_frame()

    # Step 3: Detect and classify packages
    results, masks = detect_packages(
        frame,
        model
    )

    print("\n========== PACKAGE DETECTION ==========")

    for index, item in enumerate(results, start=1):

        print(
            f"{index}. {item['color'].upper()} "
            f"-> {item['class']}"
        )

    print(f"\nTotal detected packages: {len(results)}")

    print("=======================================\n")

    # Step 4: Visualize results
    visualize_results(
        frame,
        results,
        masks
    )

    # Step 5: Display confusion matrix
    plot_confusion_matrix(matrix)

    print("\nPHASE 3 EXECUTION COMPLETED SUCCESSFULLY!")


# ==========================================================
# 13. MAIN
# ==========================================================

if __name__ == "__main__":

    run_phase3()
