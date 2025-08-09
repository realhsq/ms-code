import csv
import pandas as pd
import spacy
import Levenshtein
import sys

# 加载Spacy的英文模型（或其他语言模型，根据需要选择）
nlp = spacy.load('en_core_sci_sm')  # 使用较大的模型，包含词向量

def similarity(s1, s2):
  return Levenshtein.ratio(s1, s2)
  doc1 = nlp(s1)
  doc2 = nlp(s2)
  return doc1.similarity(doc2)

# 读取CSV文件
df = pd.read_csv('./data/biomarkerLC.csv')

# 提取compound_name列并转换为数组
compound_names_array = df['compound_name'].tolist()
compound_names_array = [s.strip().lower() for s in compound_names_array]

# 打印前几个元素以示例
print(compound_names_array[:10])  # 打印前10个元素作为示例

df2 = pd.read_csv('./data/ms2nameLC.csv')

arr = df2['MS2_name'].tolist()
arr = [s.strip().lower() for s in arr]
# arr = ['N-Acetyl-L-glutamic acid', 'Sorbitol', 'Citrulline', 'Quinone', 'Cysteine-S-sulfate', '19-Oxotestosterone', 'Arginine', 'Proline', 'Glutamate', 'Serine', 'Cysteine', 'Testosterone', 'Dihydrotestosterone', 'Phospholipids', 'Triglycerides', 'Free fatty acids', 'Cholesterol', 'Cholesterol esters', 'Adenosine', 'Nucleotides', 'Glucose', 'Lactate', 'Glucuronate', 'Choline', 'Histidine', 'Succinic acid', 'Glc', 'Serine', 'Glutaric acid', 'Lactic acid', 'GA', 'Uric acid', 'Glycine acid', 'Valine', 'Glutamate acid', 'Glucose', 'Palmitic acid', 'Uracil', 'Nornicotine', '2-Phenylpropionate', 'Eugenol', 'Malic acid', ' L-Arginine', 'Uracil', 'Uric acid', 'L-Arginine', 'Ascorbic acid', 'Histamine', 'Hydroxybutyric acid', 'Maleic acid', 'D-Cysteine', 'N-Acetylasparagine', '3-Hydroxy-2-methylpyridine-4', '5-dicarboxylate', 'Dihydroneopterin phosphate', 'Glucose', 'Lactic acid', 'Malondialdehyde']

print(arr[:10])
# sys.exit()

similarities = []

i = 1
# 比较所有可能的组合
for name1 in compound_names_array:
  print(f'第{i}个')
  i += 1
  for name2 in arr:
    if (name1 == name2):
      similarities.append(name1)
    # sim = similarity(name1, name2)
    # similarities.append((sim, name1, name2))
  
print(similarities)
sys.exit()

# 根据相似度降序排序
similarities.sort(reverse=True, key=lambda x: x[0])

# 将数据写入CSV文件
output_file = 'similarities_outputCRC_leven.csv'

with open(output_file, 'w', newline='') as csvfile:
    csv_writer = csv.writer(csvfile)
    csv_writer.writerow(['相似度', '搜索结果', 'GPT给出的'])  # 写入表头

    for sim, name1, name2 in similarities[:1000]:
        csv_writer.writerow([f"{sim:.2f}", name1, name2])

print(f"数据已写入到文件: {output_file}")
