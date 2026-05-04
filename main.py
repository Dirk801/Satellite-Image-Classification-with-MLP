# main.py
from train import hyperparameter_tuning
from model import MLP
from data import load_data

# 加载数据
X_train, y_train, X_val, y_val, X_test, y_test = load_data()

# 进行超参数调优
results, best_params = hyperparameter_tuning(MLP, X_train, y_train, X_val, y_val, epochs=10)

# 输出最优超参数
print("Best Hyperparameters:", best_params)