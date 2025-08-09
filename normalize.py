import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 读取CSV文件
data = pd.read_csv("q男原始数据不归一化.csv")

############## 选出女性
sex = ['女','男','男','男','男','女','男','女','男','男','男','女','男','女','男','女','男','女','男','女','男','男','女','男','男','男','男','女','男','男','女','男','女','女','男','女','男','女','女','男','女','男','女','女','女','男','女','男','女','男','女','女','男','女','女','女','男','男','男','女','女','男','男','女','女','男','女','女','男','女','男','女','男','女','女','男','男','男','男','男','男','女','女','男','男','男','女','男','男','男','女','女','男','男','男','女','女','女','男','男','女','男','女','女','女','男','男','女','男','女','男']

man = []
count = 0

for i in range(len(sex)):
  if sex[i] == '男':
    count += 1
  else:
    man.append(60 + i)
print(f'男性有 {count}')

# 使用 drop 方法删除指定行
data = data.drop(man)

# 重置索引，确保索引连续
data.reset_index(drop=True, inplace=True)
####################

# 查看数据的前几行
print("原始数据:")
print(data.head())

# 初始化MinMaxScaler
scaler = MinMaxScaler()

# 对数据进行归一化处理
normalized_data = scaler.fit_transform(data)

# 将归一化后的数据转换为DataFrame
normalized_df = pd.DataFrame(normalized_data, columns=data.columns)

# 输出归一化后的数据
print("归一化后的数据:")
print(normalized_df.head())

# 保存归一化后的数据到新的CSV文件
normalized_df.to_csv("q男原始数据不归一化_特征峰归一化.csv", index=False)
normalized_df.to_csv("q男原始数据不归一化_特征峰归一化正常顺序.csv", index=False)
