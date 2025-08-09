import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram

# 读取CSV文件
data = pd.read_csv("CRC原始数据不归一化_特征峰归一化.csv")

# 分开前60行和后111行
data_top = data.iloc[:111, :]
data_bottom = data.iloc[111:, :]

# 1. 对列进行层次聚类，重新排列列的顺序
column_linkage = linkage(data.T, method='ward')  # 对列进行聚类
column_dendrogram = dendrogram(column_linkage, no_plot=True)
column_order = column_dendrogram['leaves']

# 重新排列列顺序
data_top = data_top.iloc[:, column_order]
data_bottom = data_bottom.iloc[:, column_order]

# 2. 对前60行进行层次聚类，重新排列行的顺序
row_linkage_top = linkage(data_top, method='ward')  # 对前60行进行聚类
row_dendrogram_top = dendrogram(row_linkage_top, no_plot=True)
row_order_top = row_dendrogram_top['leaves']

# 3. 对后111行进行层次聚类，重新排列行的顺序
row_linkage_bottom = linkage(data_bottom, method='ward')  # 对后111行进行聚类
row_dendrogram_bottom = dendrogram(row_linkage_bottom, no_plot=True)
row_order_bottom = row_dendrogram_bottom['leaves']

# 重新排列前60行和后111行的行顺序
data_top = data_top.iloc[row_order_top, :]
data_bottom = data_bottom.iloc[row_order_bottom, :]

# 合并重新排序后的数据
sorted_data = pd.concat([data_top, data_bottom])

# 输出排序后的数据
print("重新排序后的数据:")
print(sorted_data.head())

# 保存排序后的数据到新的CSV文件
sorted_data.to_csv("CRC原始数据不归一化_特征峰归一化_聚类.csv", index=False)
