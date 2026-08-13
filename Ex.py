import cv2
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Tính histogram hướng chuyển động cho mỗi frame
def compute_direction_histogram(flow, n_bins=16):
    dx = flow[..., 0]
    dy = flow[..., 1]
    magnitude = np.sqrt(dx**2 + dy**2)
    angle = (np.arctan2(dy, dx) * 180 / np.pi) % 360  # đổi sang độ

    hist, _ = np.histogram(angle, bins=n_bins, range=(0, 360), weights=magnitude)
    hist = hist / (np.sum(hist) + 1e-6)  # chuẩn hóa
    return hist

# Trích xuất histogram tổng hợp cho video
def extract_motion_histogram(video_path, n_bins=16):
    cap = cv2.VideoCapture(video_path)
    ret, prev_frame = cap.read()
    if not ret:
        return None

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    histograms = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray,
                                            None, 0.5, 3, 15, 3, 5, 1.2, 0)
        hist = compute_direction_histogram(flow, n_bins)
        histograms.append(hist)
        prev_gray = gray

    cap.release()

    if histograms:
        return np.mean(histograms, axis=0)  # histogram trung bình toàn video
    else:
        return None

# Load toàn bộ dataset
def load_dataset(data_dir, n_bins=16):
    X, y = [], []
    label_map = {label: idx for idx, label in enumerate(sorted(os.listdir(data_dir)))}

    for label in os.listdir(data_dir):
        label_path = os.path.join(data_dir, label)
        if not os.path.isdir(label_path):
            continue
        for file in os.listdir(label_path):
            if not file.endswith(('.mp4', '.avi', '.mov')):
                continue
            video_path = os.path.join(label_path, file)
            features = extract_motion_histogram(video_path, n_bins)
            if features is not None:
                X.append(features)
                y.append(label_map[label])

    return np.array(X), np.array(y), label_map

# Huấn luyện & đánh giá
def train_and_evaluate(X, y, label_map):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')

    print(f"F1 Macro:     {f1_macro:.4f}")
    print(f"F1 Weighted: {f1_weighted:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=list(label_map.keys()))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()

# Chạy toàn bộ
if __name__ == "__main__":
    data_dir = r'Actions'  # chứa các class như walk/, run/, jump/
    X, y, label_map = load_dataset(data_dir, n_bins=16)

    if len(X) == 0:
        print("Không có dữ liệu phù hợp. Kiểm tra lại video.")
    else:
        train_and_evaluate(X, y, label_map)
