# train.py
import numpy as np
import os
import matplotlib.pyplot as plt

# =========================
# 工具函数
# =========================
plot_counter = 0

def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

# 学习率衰减
def learning_rate_decay(lr, epoch, decay_rate=0.9, decay_epoch=10):
    if epoch % decay_epoch == 0 and epoch > 0:
        return lr * decay_rate
    return lr

# L2 正则
def l2_regularization(model, lambda_):
    return lambda_ * (np.sum(model.W1 ** 2) + np.sum(model.W2 ** 2))

# 交叉熵（整数标签版）
def cross_entropy_loss(y_true, y_pred, model, lambda_):
    m = y_true.shape[0]
    log_likelihood = -np.log(y_pred[np.arange(m), y_true] + 1e-9)
    loss = np.mean(log_likelihood)
    return loss + l2_regularization(model, lambda_)

# 准确率
def evaluate_accuracy(model, X, y):
    output = model.forward(X.reshape(-1, 64*64*3))
    pred = np.argmax(output, axis=1)
    return np.mean(pred == y)

# 保存模型
def save_model(model, epoch, val_acc, model_dir,
               lr, lambda_, hidden_size, batch_size):

    create_directory(model_dir)

    filename = f"{model_dir}/model_lr_{lr}_hidden_{hidden_size}_lambda_{lambda_}_batch_{batch_size}_epoch_{epoch+1}_val_acc_{val_acc:.4f}.npz"

    np.savez(filename,
             W1=model.W1, b1=model.b1,
             W2=model.W2, b2=model.b2)

    print(f"[Saved] {filename}")
    return filename

# =========================
# 绘图（自动编号 + 文件夹）
# =========================
def plot_training_curve(val_losses, val_accuracies,
                       lr, lambda_, hidden_size, batch_size):

    global plot_counter

    folder = f"plots/lr_{lr}_hidden_{hidden_size}_lambda_{lambda_}_batch_{batch_size}"
    create_directory(folder)

    plt.figure(figsize=(12, 5))

    # loss
    plt.subplot(1, 2, 1)
    plt.plot(val_losses)
    plt.title("Validation Loss")

    # acc
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title("Validation Accuracy")

    plt.tight_layout()

    path = f"{folder}/curve_{plot_counter}.png"
    plt.savefig(path, dpi=300)
    plt.close()

    plot_counter += 1

# =========================
# 核心训练函数
# =========================
def train(model,
          X_train, y_train,
          X_val, y_val,
          epochs, batch_size,
          initial_lr, lambda_,
          hidden_size,
          model_dir='saved_models'):

    num_train = X_train.shape[0]

    best_val_acc = 0
    best_model_path = None

    val_losses = []
    val_accuracies = []

    lr = initial_lr

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")

        # shuffle
        idx = np.random.permutation(num_train)
        X_train_shuffled = X_train[idx]
        y_train_shuffled = y_train[idx]

        # mini-batch
        for i in range(0, num_train, batch_size):
            X_batch = X_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]

            X_batch = X_batch.reshape(-1, 64*64*3)

            # forward
            model.forward(X_batch)

            # ❗关键修改点：只传 y，不传 X
            model.backward(y_batch, lr)

        # 学习率衰减
        lr = learning_rate_decay(lr, epoch)

        # 验证
        val_output = model.forward(X_val.reshape(-1, 64*64*3))
        val_loss = cross_entropy_loss(y_val, val_output, model, lambda_)
        val_acc = evaluate_accuracy(model, X_val, y_val)

        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = save_model(
                model, epoch, val_acc,
                model_dir,
                initial_lr, lambda_, hidden_size, batch_size
            )

    print(f"Best Val Acc: {best_val_acc:.4f}")

    # 画图
    plot_training_curve(val_losses, val_accuracies,
                        initial_lr, lambda_, hidden_size, batch_size)

    return best_val_acc, best_model_path


# =========================
# 超参数搜索
# =========================
def hyperparameter_tuning(model_class,
                          X_train, y_train,
                          X_val, y_val,
                          epochs=10):

    learning_rates = [0.001, 0.01]
    hidden_sizes = [64, 128, 256]
    lambdas = [0.0001, 0.001, 0.01]
    batch_sizes = [32, 64]

    best_acc = 0
    best_params = {}
    best_model_path = None

    results = []

    for lr in learning_rates:
        for hidden in hidden_sizes:
            for lam in lambdas:
                for batch in batch_sizes:

                    print("="*50)
                    print(f"lr={lr}, hidden={hidden}, lambda={lam}, batch={batch}")

                    model = model_class(
                        input_size=12288,
                        hidden_size=hidden,
                        output_size=10,
                        activation='relu'
                    )

                    val_acc, model_path = train(
                        model,
                        X_train, y_train,
                        X_val, y_val,
                        epochs,
                        batch,
                        lr,
                        lam,
                        hidden
                    )

                    results.append({
                        'lr': lr,
                        'hidden': hidden,
                        'lambda': lam,
                        'batch': batch,
                        'val_acc': val_acc
                    })

                    if val_acc > best_acc:
                        best_acc = val_acc
                        best_params = {
                            'learning_rate': lr,
                            'hidden_size': hidden,
                            'lambda': lam,
                            'batch_size': batch
                        }
                        best_model_path = model_path

    print("\n===== FINAL RESULT =====")
    print(f"Best validation accuracy: {best_acc:.4f}")
    print(f"Best hyperparameters: {best_params}")
    print(f"Best model saved: {best_model_path}")

    return results, best_params