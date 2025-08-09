import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import csv
import sys

# class CNNClassifier(nn.Module):
#   def __init__(self):
#     super(CNNClassifier, self).__init__()
#     self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
#     self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
#     self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)
#     self.fc1 = nn.Linear(32 * 97 * 2, 128)  # 根据输入向量的大小调整
#     self.fc2 = nn.Linear(128, 1)

#   def forward(self, x):
#     x = torch.relu(self.conv1(x))
#     x = self.pool(x)
#     x = torch.relu(self.conv2(x))
#     x = self.pool(x)
#     x = x.view(-1, 32 * 97 * 2)  # 根据输入向量的大小调整
#     x = torch.relu(self.fc1(x))
#     x = self.fc2(x).squeeze()
#     return x

# # 创建模型实例
# model = CNNClassifier()

# # 定义损失函数和优化器
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)  # 初始学习率为0.001

# # 创建模型实例
# model = CNNClassifier()

# # 定义损失函数和优化器
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)  # 初始学习率为0.001

# 定义 MLP 模型
class MLP(nn.Module):
  def __init__(self):
    super(MLP, self).__init__()
    self.flatten = nn.Flatten()  # 展平层，将输入展平为二维张量
    self.fc1 = nn.Linear(385*2, 128)
    self.fc2 = nn.Linear(128, 1)  # 输出单个值
    self.sigmoid = nn.Sigmoid()
      
  def forward(self, x):
    x = torch.flatten(x, 1)
    x = torch.relu(self.fc1(x))
    x = self.fc2(x)
    x = self.sigmoid(x)  # 使用sigmoid激活函数
    return x

# 创建模型实例
model = MLP()

# 定义损失函数和优化器
criterion = nn.BCELoss()  # 二分类问题常用的交叉熵损失函数
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # Adam 优化器，初始学习率设置为 0.001

# 假设 vectors 是一个包含了 60 个 385*2 的二维向量的列表
# 这里需要根据你的实际情况进行修改
# vectors 的形状为 (60, 385, 2)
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

# 转换为 Dataset
train_dataset = TensorDataset(train_vectors, train_labels)
test_dataset = TensorDataset(test_vectors, test_labels)

# 创建 DataLoader
batch_size = 1
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 训练模型
num_epochs = 100
for epoch in range(num_epochs):
  model.train()
  running_loss = 0.0
  correct = 0
  total = 0
  for inputs, labels in train_loader:
    # 清零梯度
    optimizer.zero_grad()
    # 前向传播
    print(inputs.tolist())
    sys.exit()
    outputs = model(inputs)
    loss = criterion(outputs, labels.unsqueeze(1).float())
    # 反向传播和优化
    loss.backward()
    optimizer.step()
    # 统计预测正确的数量
    predicted = (outputs >= 0.5).long()
    total += labels.size(0)
    correct += (predicted == labels).sum().item()
    running_loss += loss.item() * inputs.size(0)
  
  # 打印训练结果
  print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss / total:.4f}, Accuracy: {correct / total:.4f}')

# 在测试集上评估模型
model.eval()
correct = 0
total = 0
with torch.no_grad():
  for inputs, labels in test_loader:
    outputs = model(inputs.unsqueeze(1))  # 添加一个通道维度
    predicted = (outputs >= 0.5).long()
    total += labels.size(0)
    correct += (predicted == labels).sum().item()

print(f'Test Accuracy: {correct / total:.4f}')
