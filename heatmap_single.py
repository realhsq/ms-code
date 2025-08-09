import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import matplotlib.colors as mcolors
import sys

# 读取CSV文件
data = pd.read_csv("q男原始数据不归一化_特征峰归一化.csv")

# 分开前60行和后111行
data_top = data.iloc[:60, :]
data_bottom = data.iloc[60:, :]

# 随机调换前60行的顺序
data_top_shuffled = data_top.sample(frac=1).reset_index(drop=True)

# 随机调换后111行的顺序
data_bottom_shuffled = data_bottom.sample(frac=1).reset_index(drop=True)

# 合并随机调换后的数据
data = pd.concat([data_top_shuffled, data_bottom_shuffled], ignore_index=True)

# 根据描述，数据的前183行类别为CRC，接下来180行类别为F，依次类推
# 添加类别标签
labels = (['w'] * 60 + ['H'] * 60)

# 将类别标签添加到数据框中
data['Category'] = labels

# 设置主题和字体大小
sns.set_theme(font_scale=1.5)

# 提取列标签并转换为浮点数（假设列标签为字符串类型）
column_labels = data.columns[:-1].astype(float)

# 定义三种颜色的渐变范围
cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", [(0, (0.443, 0.812, 0.788)), (0.5, (1, 1, 1)), (1, (1, 0, 0))])

# 绘制热力图
plt.figure(figsize=(10, 25))
ax = sns.heatmap(data.drop(columns=['Category']), cmap=cmap, cbar_kws={'label': 'Intensity (100%)'})

# 修改colorbar刻度标签
colorbar = ax.collections[0].colorbar
colorbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])
colorbar.set_ticklabels(['0', '20', '40', '60', '80', '100'])

# 调整colorbar刻度标签的字号和粗细
colorbar.set_label('Intensity(100%)', fontsize=40)
colorbar.ax.yaxis.set_tick_params(labelsize=40, width=2)  # 字号14，刻度线宽2
for tick in colorbar.ax.yaxis.get_ticklabels():
  tick.set_fontsize(40)  # 调整字号


# 设置标题和轴标签
# plt.title("Heatmap of Normalized Data")
# plt.xlabel("X Axis Label")
# plt.ylabel("Y Axis Label")

# 设置Y轴刻度标签
unique_labels = data['Category'].unique()
y_positions = [data[data['Category'] == label].index.max() + 0.5 for label in unique_labels]  # 设置Y轴位置
# ax.set_yticks(y_positions)
# ax.set_yticklabels(unique_labels)
ax.set_yticks([])

# 设置X轴刻度标签，保留两位小数，设置为每100个显示一个标签
# ax.set_xticks(range(0, len(column_labels), 100))
# ax.set_xticklabels([f'{label:.2f}' for label in column_labels[::100]], rotation=90)
ax.set_xticks([])

# 标出每个类别的范围
for i, category in enumerate(unique_labels):
  start_index = data[data['Category'] == category].index.min()
  end_index = data[data['Category'] == category].index.max() + 1
  
  ax.axhline(end_index, color='white', linestyle='-', linewidth=1)

plt.show()