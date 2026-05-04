# weights.py
import numpy as np
import matplotlib.pyplot as plt
import os


# =========================
# 配置
# =========================
MODEL_PATH = "saved_models/model_lr_0.01_hidden_256_lambda_0.001_batch_32_epoch_9_val_acc_0.5174.npz"
IMG_SIZE = 64
NUM_FILTERS = 16   # 显示多少个神经元
USE_GRAYSCALE = False  # True=灰度显示，更容易看结构


# =========================
# 加载模型
# =========================
def load_weights(model_path):
    data = np.load(model_path)
    W1 = data["W1"]
    print(f"[Loaded] W1 shape: {W1.shape}")
    return W1


# =========================
# 可视化函数（增强版）
# =========================
def visualize_weights(W1, img_size=64, num_filters=16, save_path="weight_vis.png", grayscale=False):
    """
    W1: (input_dim, hidden_size)
    """

    # ---------- 1. 计算“重要性” ----------
    strength = np.linalg.norm(W1, axis=0)  # 每个神经元强度

    # 选 strongest filters
    top_idx = np.argsort(strength)[-num_filters:]

    print(f"[Info] Visualizing top {num_filters} strongest neurons")

    # ---------- 2. 画图 ----------
    cols = int(np.sqrt(num_filters))
    rows = int(np.ceil(num_filters / cols))

    plt.figure(figsize=(cols * 2, rows * 2))

    for i, idx in enumerate(top_idx):
        w = W1[:, idx]

        # reshape回图像
        w_img = w.reshape(img_size, img_size, 3)

        # ---------- 3. 对比度增强（关键） ----------
        w_img = (w_img - np.mean(w_img)) / (np.std(w_img) + 1e-8)
        w_img = np.clip(w_img, -2, 2)
        w_img = (w_img + 2) / 4  # 映射到 [0,1]

        plt.subplot(rows, cols, i + 1)

        if grayscale:
            plt.imshow(w_img[:, :, 0], cmap='gray')
        else:
            plt.imshow(w_img)

        plt.axis('off')
        plt.title(f"Neuron {idx}")

    plt.tight_layout()

    # ---------- 4. 保存 ----------
    os.makedirs("weight_plots", exist_ok=True)
    save_file = os.path.join("weight_plots", save_path)

    plt.savefig(save_file, dpi=300)
    plt.close()

    print(f"[Saved] {save_file}")


# =========================
# 主函数
# =========================
if __name__ == "__main__":
    W1 = load_weights(MODEL_PATH)

    visualize_weights(
        W1,
        img_size=IMG_SIZE,
        num_filters=NUM_FILTERS,
        save_path="top_filters.png",
        grayscale=USE_GRAYSCALE
    )