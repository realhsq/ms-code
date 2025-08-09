# import os
# import shutil
# import re

# # 定义文件夹路径
# source_dir = './2++++Q'
# target_dir = './20240905'

# # 确保目标文件夹存在
# os.makedirs(target_dir, exist_ok=True)

# # 遍历源文件夹中的所有文件
# for filename in os.listdir(source_dir):
#     # 构建完整文件路径
#     source_file_path = os.path.join(source_dir, filename)
    
#     # 只处理文件，不处理文件夹
#     if os.path.isfile(source_file_path):
#       # 检查文件名前缀是否为CRC
#       if filename.startswith('Q'):
#         # 拆分文件名获取'-'的位置
#         parts = re.split(r'-|_', filename)
        
#         # 确保文件名格式符合要求
#         if len(parts) >= 4:
#           # 获取第一个'-'和第二个'-'之间的数字并加上30
#           num1 = parts[1]
          
#           # 获取第二个'-'和第三个'-'之间的数字
#           num2 = parts[2]
          
#           # 拼接新的文件名前缀
#           new_prefix = f'Q{num1}-{num2}'
          
#           # 构建新文件名
#           new_filename = new_prefix + '.txt'
        
#           # 构建目标文件路径
#           target_file_path = os.path.join(target_dir, new_filename)
          
#           # 复制并重命名文件
#           shutil.copy(source_file_path, target_file_path)

# print(f"文件已成功从 {source_dir} 复制并重命名到 {target_dir}")


# import csv

# # 定义CSV文件路径
# csv_file_path = './patients_health.csv'

# # 定义CSV文件内容
# header = ['patientID', 'health']
# rows = []

# for i in range(1, 11):
#     for _ in range(3):
#         rows.append([f'J{i}', 'J'])

# for i in range(1, 11):
#     for _ in range(3):
#         rows.append([f'Q{i}', 'Q'])

# # 添加C1-C61，每个连续重复三遍，health为crc
# for i in range(1, 62):
#     for _ in range(3):
#         rows.append([f'C{i}', 'crc'])

# # 添加F1-F15，每个连续重复三遍，health为f
# for i in range(1, 61):
#     for _ in range(3):
#         rows.append([f'F{i}', 'f'])

# # 添加H1-H75，每个连续重复三遍，health为h
# for i in range(1, 112):
#     for _ in range(3):
#         rows.append([f'H{i}', 'h'])

# for i in range(1, 61):
#     for _ in range(3):
#         rows.append([f'Q{i}', 'q'])

# for i in range(1, 61):
#     for _ in range(3):
#         rows.append([f'R{i}', 'r'])

# # 添加W1-W60，每个连续重复三遍，health为w
# for i in range(1, 61):
#     for _ in range(3):
#         rows.append([f'W{i}', 'w'])

# 将数据写入CSV文件
# with open(csv_file_path, 'w', newline='') as csvfile:
#     csvwriter = csv.writer(csvfile)
#     csvwriter.writerow(header)  # 写入表头
#     csvwriter.writerows(rows)   # 写入数据行

# print(f"CSV文件已成功生成：{csv_file_path}")



# 归一化
import pandas as pd

# 读取CSV文件，从第二行开始读取数据（跳过第一行）
df = pd.read_csv('output_JQ.csv', skiprows=1, header=None)

# 定义归一化函数
def normalize(row):
    max_value = row.max()
    return row / max_value

# 对每行数据进行归一化处理
normalized_df = df.apply(normalize, axis=1)

# 如果需要保存归一化后的数据到新的CSV文件
normalized_df.to_csv('normalized_JQ.csv', index=False, header=False)

print("数据已归一化并保存到 normalized_file.csv")

# 取平均
# import pandas as pd
# import numpy as np
# import sys

# # 读取CSV文件
# data = pd.read_csv('output.csv')

# # 从第二行起，每三行合并成一行，取平均值
# averaged_rows = []
# for i in range(0, len(data), 3):
#     if i + 2 < len(data):
#         avg_row = data.iloc[i:i+3].mean()
#         averaged_rows.append(avg_row)

# # 将第一行和平均值合并
# output_data = pd.DataFrame(averaged_rows)

# # 输出到新的CSV文件
# output_data.to_csv('output_avg.csv', index=False)

# print("处理完成，结果已保存到 output_avg.csv")
