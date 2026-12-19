import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Xac dinh thu muc CNN
CNN_DIR = Path(__file__).resolve().parents[1]

# Thu muc ket qua huan luyen
RUN_DIR = (
    CNN_DIR / "outputs" / "improvement"
    / "K7_FPN_20261219_015200"
)

# File chua so lieu danh gia thuc te
JSON_PATH = RUN_DIR / "decision.json"

# Thu muc luu anh bao cao
OUTPUT_DIR = RUN_DIR / "confusion_matrices"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Doc du lieu JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

epoch = data["selected_epoch"]


# Ham ve ma tran nham lan
def plot_matrix(info, title, filename, note):
    matrix = np.array(info["matrix"])
    labels = info["labels"]

    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels, rotation=25)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground truth")
    ax.set_title(title, fontweight="bold")

    # Hien thi so luong trong tung o
    threshold = matrix.max() / 2

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                fontsize=14,
                color="white" if value > threshold
                else "black"
            )

    fig.text(
        0.5, 0.02, note,
        ha="center", fontsize=9
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    save_path = OUTPUT_DIR / filename

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Da luu:", save_path)


# Ve ma tran cho validation va test
for split in ["validation", "test"]:

    metrics = data[split]

    thresholds = metrics["operating_point"]["per_class"]

    fire_conf = thresholds["fire"]["confidence_threshold"]
    smoke_conf = thresholds["smoke"]["confidence_threshold"]

    note = (
        f"Epoch {epoch} | Images: {metrics['images']} | "
        f"Fire conf: {fire_conf} | Smoke conf: {smoke_conf}"
    )

    # Ma tran phat hien doi tuong
    plot_matrix(
        metrics["detection_confusion"],
        f"Detection Confusion Matrix - {split.title()}",
        f"{split}_detection_confusion.png",
        note + "\nIoU = 0.5; Background/Background undefined"
    )

    # Ma tran hien dien lua khoi tren anh
    plot_matrix(
        metrics["image_presence_confusion"],
        f"Image Presence Confusion Matrix - {split.title()}",
        f"{split}_image_presence_confusion.png",
        note
    )

print("\nHOAN THANH XUAT 4 ANH MA TRAN NHAM LAN")
print("Thu muc:", OUTPUT_DIR)