# Satellite-Image-Classification-with-MLP
环境依赖
使用 Python 3.8 及以上版本。
需要安装numpy matplotlib pilloW

运行训练
python main.py
功能：
加载数据集
进行网格搜索（learning rate / hidden size / lambda / batch size）
自动保存验证集最优模型
生成训练曲线图（Loss / Accuracy）

测试
python test.py
输出内容：
测试集准确率（Accuracy）
混淆矩阵（Confusion Matrix）
