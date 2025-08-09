import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np
import csv
import sys

# 打开 CSV 文件
rows = []
with open('output.csv', newline='') as csvfile:
  # 创建 CSV 读取器
  reader = csv.reader(csvfile)
  # 逐行读取数据
  for row in reader:
    # 每一行的数据都是一个列表，可以根据需要进行处理
    row = [float(x) for x in row]
    rows.append(row)

vectors = []
for i in range(len(rows) - 1):
  eles = []
  for j in range(385):
    ele = [rows[0][j], rows[i + 1][j]]
    eles.append(ele)
  vectors.append(eles)

name = []
for i in range(1, 31):
    name.extend([f'C{i}'] * 3)
for i in range(1, 31):
    name.extend([f'H{i}'] * 3)

# 标签，假设有 10 个类别
labels = [0] * 90
labels.extend([1]* 90)

# 将列表转换为张量
vectors_tensor = torch.tensor(vectors, dtype=torch.float32)
labels_tensor = torch.tensor(labels)
print(vectors_tensor.shape)
print(labels_tensor.shape)

# 将数据按顺序每三个一组变成新的张量
new_vectors_tensor = vectors_tensor.view(60, 3, 385, 2)
new_labels_tensor = labels_tensor.view(60, 3)

# 划分训练集和测试集
train_vectors, test_vectors, train_labels, test_labels = train_test_split(new_vectors_tensor, new_labels_tensor, test_size=0.7, random_state=42)

# 恢复至三维和一维的张量
train_vectors = train_vectors.view(-1, 385, 2)
train_labels = train_labels.view(-1)
test_vectors = test_vectors.view(-1, 385, 2)
test_labels = test_labels.view(-1)

# 打印恢复后的张量形状
print("训练集形状：", train_vectors.shape, train_labels.shape)
print("测试集形状：", test_vectors.shape, test_labels.shape)

X_train = train_vectors.numpy().reshape(54, 385 * 2)
X_test = test_vectors.numpy().reshape(126, 385 * 2)
y_train = train_labels.numpy()
y_test = test_labels.numpy()

# 特征缩放
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 创建决策树分类器
clf = LogisticRegression()

# 在训练集上拟合分类器
clf.fit(X_train_scaled, y_train)

# 使用训练后的模型进行预测
y_pred = clf.predict(X_test_scaled)

# 计算模型的准确性
accuracy = accuracy_score(y_test, y_pred)
print("模型的准确性:", accuracy)

test_prob = clf.predict_proba(X_test_scaled)
train_prob = clf.predict_proba(X_train_scaled)
a = []
b = []
for i in test_prob:
  a.append(i[1])
for i in train_prob:
  b.append(i[1])
print(len(a))
print(len(b))

# CSV文件名
csv_filename = 'data.csv'

# 写入CSV文件
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerows([a, y_test, b, y_train])

print("CSV文件已写入成功。")

# 导出CSV文件路径
exported_csv_filename = 'exported_data.csv'

# 读取CSV文件并导出
with open(csv_filename, 'r') as csvfile:
    with open(exported_csv_filename, 'w') as exported_csvfile:
        exported_csvfile.write(csvfile.read())