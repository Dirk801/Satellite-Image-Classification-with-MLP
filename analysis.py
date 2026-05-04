# analysis.py

import numpy as np
import matplotlib.pyplot as plt
from data import load_data
from model import MLP

# -----------------------
# 类别名称（必须和 data.py 顺序一致）
# -----------------------
CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]


# -----------------------
# 加载模型
# -----------------------
def load_model(model_path, input_size=12288, hidden_size=256, output_size=10):
    model = MLP(input_size, hidden_size, output_size)

    data = np.load(model_path)
    model.W1 = data["W1"]
    model.b1 = data["b1"]
    model.W2 = data["W2"]
    model.b2 = data["b2"]

    print(f"[Loaded model] {model_path}")
    return model


# -----------------------
# 预测
# -----------------------
def predict(model, X):
    X = X.reshape(-1, 64*64*3)
    probs = model.forward(X)
    return np.argmax(probs, axis=1)


# -----------------------
# 错例可视化（带类别名）
# -----------------------
def show_errors(X, y_true, y_pred, num_show=9):
    wrong_idx = np.where(y_true != y_pred)[0]

    print(f"\nTotal wrong samples: {len(wrong_idx)}")

    if len(wrong_idx) == 0:
        print("No misclassified samples 🎉")
        return

    num_show = min(num_show, len(wrong_idx))

    plt.figure(figsize=(10, 10))

    for i in range(num_show):
        idx = wrong_idx[i]

        true_name = CLASS_NAMES[y_true[idx]]
        pred_name = CLASS_NAMES[y_pred[idx]]

        plt.subplot(3, 3, i+1)
        plt.imshow(X[idx])
        plt.title(f"T: {true_name}\nP: {pred_name}", fontsize=9)
        plt.axis("off")

    plt.suptitle("Misclassified Samples")
    plt.tight_layout()
    plt.show()


# -----------------------
# 混淆矩阵
# -----------------------
def confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    return cm


# -----------------------
# 找最容易混淆的类别 ⭐
# -----------------------
def analyze_confusions(cm, top_k=5):
    print("\nTop confused class pairs:")

    pairs = []

    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j:
                pairs.append((cm[i][j], i, j))

    pairs.sort(reverse=True)

    for count, i, j in pairs[:top_k]:
        print(f"{CLASS_NAMES[i]} → {CLASS_NAMES[j]} : {count}")


# -----------------------
# 自动生成报告文本 ⭐
# -----------------------
def generate_report_text(cm):
    print("\n===== Suggested Report Text =====\n")

    pairs = []

    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j:
                pairs.append((cm[i][j], i, j))

    pairs.sort(reverse=True)

    top_pairs = pairs[:3]

    print("Common misclassification patterns include:\n")

    for count, i, j in top_pairs:
        print(f"- {CLASS_NAMES[i]} vs {CLASS_NAMES[j]}:")
        print("  These classes share similar visual characteristics such as color or texture.\n")

    print("These results suggest that the MLP model struggles to capture spatial features.\n")


# -----------------------
# 主函数
# -----------------------
if __name__ == "__main__":

    # 1️⃣ 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    # 2️⃣ 模型路径（改成你的）
    model_path = "saved_models/model_lr_0.01_hidden_256_lambda_0.001_batch_32_epoch_9_val_acc_0.5174.npz"

    model = load_model(model_path)

    # 3️⃣ 预测
    y_pred = predict(model, X_test)

    # 4️⃣ 错例可视化
    show_errors(X_test, y_test, y_pred)

    # 5️⃣ 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # 6️⃣ 分析最容易混淆类别
    analyze_confusions(cm)

    # 7️⃣ 自动生成报告文本
    generate_report_text(cm)