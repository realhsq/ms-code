# import numpy as np
# import os
# import sys

# def read_file(file_path):
#   with open(file_path, 'r') as file:
#     lines = file.readlines()
#   data = [line.strip().split() for line in lines]
#   return np.array(data, dtype=float)

# for i in range(1, 61):
#   # 读取三个文件的数据
#   data1 = read_file(os.path.join('20240605', f'W{i}-1.txt'))
#   data2 = read_file(os.path.join('20240605', f'W{i}-2.txt'))
#   data3 = read_file(os.path.join('20240605', f'W{i}-3.txt'))

#   # 确保文件行数相同
#   assert len(data1) == len(data2) == len(data3), "所有文件必须具有相同的行数"

#   # 初始化输出数组
#   output_data = []

#   # 处理每一行
#   for row1, row2, row3 in zip(data1, data2, data3):
#     assert row1[0] == row2[0] == row3[0], "每行的第一个数必须相同"
#     avg_value = np.mean([row1[1], row2[1], row3[1]])
#     output_data.append([row1[0], avg_value])

#   # 将结果写入新的文件
#   with open(os.path.join('20240605_avg', f'W{i}.txt'), 'w') as output_file:
#     for row in output_data:
#       output_file.write(f"{row[0]} {row[1]}\n")

import csv

# 定义CSV文件路径
csv_file_path = './patients_health.csv'

# 定义CSV文件内容
header = ['patientID', 'health']
rows = []

# 添加C1-C61，每个连续重复三遍，health为crc
for i in range(1, 62):
    rows.append([f'C', 'crc'])

# 添加F1-F15，每个连续重复三遍，health为f
for i in range(1, 61):
    rows.append([f'F', 'f'])

# 添加H1-H75，每个连续重复三遍，health为h
for i in range(1, 112):
    rows.append([f'H', 'h'])

for i in range(1, 61):
    rows.append([f'Q', 'q'])

for i in range(1, 61):
    rows.append([f'R', 'r'])

# 添加W1-W60，每个连续重复三遍，health为w
for i in range(1, 61):
    rows.append([f'W', 'w'])

# 将数据写入CSV文件
with open(csv_file_path, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    csvwriter.writerow(header)  # 写入表头
    csvwriter.writerows(rows)   # 写入数据行

print(f"CSV文件已成功生成：{csv_file_path}")
