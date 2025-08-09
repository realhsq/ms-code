from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import StratifiedShuffleSplit
import csv
import sys
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
import matplotlib.pyplot as plt

data = []
with open('normalized_oriavg.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]
    data.append(row_float)

CRC = []
F = []
H = []
Q = []
R = []
W = []

for i in range(0, 61):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  CRC.append(ele)
for i in range(61, 121):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  F.append(ele)
for i in range(121, 232):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  H.append(ele)
for i in range(232, 292):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  Q.append(ele)
for i in range(292, 352):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  R.append(ele)
for i in range(352, 412):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  W.append(ele)

CRC = np.array(CRC)
F = np.array(F)
H = np.array(H)
Q = np.array(Q)
R = np.array(R)
W = np.array(W)

data = {
  'CRC': CRC,
  'F': F,
  'H': H,
  'Q': Q,
  'R': R,
  'W': W
}

# 定义一个函数来计算组内样本之间的余弦相似度
def calculate_group_cosine_similarity(group_data):
    similarities = cosine_similarity(group_data)
    # 提取上三角矩阵的非对角元素
    upper_tri_indices = np.triu_indices_from(similarities, k=1)
    return similarities[upper_tri_indices]

# 计算每个组的余弦相似度
group_cosine_similarities = {}
for group, group_data in data.items():
    group_cosine_similarities[group] = calculate_group_cosine_similarity(group_data)

# 准备数据用于绘图
plot_data = []
for group, similarities in group_cosine_similarities.items():
    for sim in similarities:
        plot_data.append({'Group': group, 'Cosine Similarity': sim})

plot_df = pd.DataFrame(plot_data)
plot_df.to_csv('plot_data.csv', index=False)


# 绘制岭图
# plt.figure(figsize=(12, 8))
fig, ax = plt.subplots()
sns.violinplot(x='Cosine Similarity', y='Group', data=plot_df, inner=None, scale='width', ax=ax)
# 获取所有小提琴
for violin in ax.collections:
    path = violin.get_paths()[0]
    vertices = path.vertices
    vertices[vertices[:, 1] < 0, 1] = 0
# sns.stripplot(x='Cosine Similarity', y='Group', data=plot_df, color='k', alpha=0.5, jitter=True)
plt.title('Distribution of Cosine Similarity Scores Within Groups', fontsize=16)
plt.xlabel('Cosine Similarity', fontsize=14)
plt.ylabel('Group', fontsize=14)
plt.show()