import re
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import Counter
from scipy.stats import skew
from matplotlib.ticker import MaxNLocator

# 读取日志文件
with open('wyj.txt', 'r') as f:
    log_content = f.readlines()

# 改进后的数据提取逻辑
token_counts = []
abnormal_count = 0

i = 0
while i < len(log_content):
    line = log_content[i]
    # 匹配当前行的token值
    token_match = re.search(r'Generated tokens=(\d+)', line)
    
    if token_match:
        # 检查下一行是否包含"异常结束"
        if i+1 < len(log_content) and "异常结束" in log_content[i+1]:
            abnormal_count += 1
            i += 2  # 跳过当前行和下一行
            continue
        # 检查当前行是否包含"异常结束"（有些日志可能在同一行）
        if "异常结束" in line:
            abnormal_count += 1
            i += 1
            continue
            
        token_counts.append(int(token_match.group(1)))
    i += 1

percentiles = [50, 90, 95, 99, 99.9]
p50, p90, p95, p99, p99_9 = np.percentile(token_counts, percentiles)

print(f"""
P50 (中位数): {p50:.1f}
P90: {p90:.1f}
P95: {p95:.1f}
P99: {p99:.1f}
P99.9: {p99_9:.1f}
""")

# 计算累计百分位数（精度0.1%）
percentiles = np.arange(0, 100.1, 0.1)
values = np.percentile(token_counts, percentiles)

# 计算一阶差分（斜率）
diffs = np.diff(values)

# 动态阈值（均值+2标准差）
threshold = np.mean(diffs) + 2 * np.std(diffs)

# 找到第一个超过阈值的突变点
tail_start_idx = np.where(diffs > threshold)[0]
if len(tail_start_idx) > 0:
    tail_start_idx = tail_start_idx[0]  # 取第一个突变点
    tail_start_value = values[tail_start_idx]
    tail_start_percentile = percentiles[tail_start_idx]
else:
    tail_start_value = values[-1]  # 若无突变点则取最大值
    tail_start_percentile = 100

# 打印结果
print(f"""
=== 长尾起始点检测结果 ===
长尾起始值: {tail_start_value:.1f} tokens
对应百分位: P{tail_start_percentile:.1f}
（即 {tail_start_percentile:.1f}% 的数据 ≤ 此值）
""")

group_size = 256
threshold = 950

over_counts = []
for i in range(0, len(token_counts), group_size):
    group = token_counts[i:i + group_size]
    count = sum(1 for x in group if x > threshold)
    over_counts.append(count)

# 计算分布统计量
dist = Counter(over_counts)
total_groups = len(over_counts)
mean_count = np.mean(over_counts)
max_count = max(over_counts) if over_counts else 0

# 打印结果
print(f"""
=== 超过 {threshold} 的数值数量分布 ===
总组数: {total_groups}
平均每组超限数: {mean_count:.1f}
最大单组超限数: {max_count}
--------------------------
详细分布:
""")

# 打印分布直方图（文本版）
max_bin = max(dist.keys()) if dist else 0
for cnt in range(0, max_bin + 1):
    freq = dist.get(cnt, 0)
    bar = '■' * int(freq / max(1, total_groups) * 50)  # 比例缩放
    print(f"{cnt:>2}次: {freq:>3}组 | {bar}")

# 打印极端值信息
if max_count >= group_size * 0.5:  # 如果超过半数数据超限
    max_groups = [i for i, x in enumerate(over_counts) if x == max_count]
    print(f"\n警告: 组 {max_groups[:3]} 等 {len(max_groups)} 个组中超过{max_count}个值 > {threshold}")

# top_n = 1  # 每组取最长的2个数
# top_values = []
# group_indices = []

# for i in range(0, len(token_counts), group_size):
#     group = token_counts[i:i + group_size]
#     if len(group) < 1:
#         continue
    
#     # 获取最大的top_n个值（降序排列）
#     sorted_group = sorted(group, reverse=True)[:top_n]
#     top_values.extend(sorted_group)
    
#     # 记录组号（用于x轴标签）
#     group_indices.extend([f"G{i//group_size+1}"] * len(sorted_group))
    
    
# # 创建直方图
# plt.figure(figsize=(10, 6))
# plt.hist(top_values, bins=30, color='skyblue', edgecolor='navy', alpha=0.7)

# # 设置坐标轴范围
# plt.xlim(0, 2100)  # 强制横坐标范围为0-2000
# plt.ylim(0, None)  # 自动调整纵坐标

# # 添加标签和标题
# plt.xlabel('Token Count', fontsize=12)
# plt.ylabel('Frequency', fontsize=12)
# plt.title(f'Distribution of Top {top_n} Values per {group_size} Samples', fontsize=14)
# plt.grid(True, alpha=0.3)

# # 保存和显示
# plt.tight_layout()
# plt.savefig(f'top_token_counts_{group_size}.png', dpi=300, bbox_inches='tight')
# # plt.show()

# # 输出统计信息
# print(f"""
# === Top Values Analysis ===
# Total Groups Processed: {len(token_counts)//group_size}
# Max Value Overall: {max(top_values)}
# Min of Top Values: {min(top_values)}
# Average of Top {top_n}: {np.mean(top_values):.1f}
# """)

# skewness_values = []
# group_ranges = []

# for i in range(0, len(token_counts) - group_size + 1, group_size):
#     group = token_counts[i:i + group_size]
#     skewness_values.append(skew(group))
#     group_ranges.append(f"{i+1}-{i+group_size}")
# skewness_values = np.array(skewness_values)

# # 计算统计指标（仅正常样本）
# mean_tokens = np.mean(token_counts)
# median_tokens = np.median(token_counts)
# token_freq = Counter(token_counts)

# # 设置Matplotlib样式
# plt.style.use('ggplot')
# plt.rcParams['font.family'] = 'DejaVu Sans'  # 避免中文乱码

# # 创建画布
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# # --- 子图1：偏度分布直方图 ---
# n, bins, patches = ax1.hist(skewness_values, bins=20, color='skyblue', edgecolor='navy', alpha=0.7)
# ax1.axvline(x=0, color='red', linestyle=':', linewidth=1.5)
# ax1.set_xlabel('Skewness Coefficient', fontsize=12)
# ax1.set_ylabel('Frequency', fontsize=12)
# ax1.set_title('Distribution of Skewness Values\n(Group Size = 8)', fontsize=14, pad=15)

# # 添加统计标注
# stats_text = f"""
# Mean = {np.mean(skewness_values):.2f}
# Median = {np.median(skewness_values):.2f}
# Std Dev = {np.std(skewness_values):.2f}
# """
# ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, 
#          fontsize=11, verticalalignment='top', bbox=dict(alpha=0.2))

# # --- 子图2：偏度趋势图 ---
# ax2.plot(np.arange(len(skewness_values)), skewness_values, 
#          marker='o', markersize=5, linestyle='-', linewidth=1, alpha=0.8, color='steelblue')
# ax2.axhline(y=0, color='red', linestyle=':', linewidth=1.5)

# # 标记异常值
# threshold = np.median(skewness_values) + 2*np.std(skewness_values)
# outliers = np.where(skewness_values > threshold)[0]
# ax2.scatter(outliers, skewness_values[outliers], color='red', s=100, 
#             label=f'Outliers (> {threshold:.1f})')

# ax2.set_xlabel('Group Index', fontsize=12)
# ax2.set_ylabel('Skewness Value', fontsize=12)
# ax2.set_title('Skewness Trend Across Groups', fontsize=14, pad=15)
# ax2.legend()
# ax2.grid(True, alpha=0.2)
# ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

# plt.tight_layout()
# plt.savefig('token_skewness_analysis_bs64.png', dpi=300, bbox_inches='tight')
# plt.close()

# # 输出报告
# print(f"""
# === Token Counts Skewness Analysis ===
# Total Groups Analyzed: {len(skewness_values)}
# Right-Skewed Groups: {sum(s > 0 for s in skewness_values)} ({(sum(s > 0 for s in skewness_values)/len(skewness_values))*100:.1f}%)
# Left-Skewed Groups: {sum(s < 0 for s in skewness_values)} ({(sum(s < 0 for s in skewness_values)/len(skewness_values))*100:.1f}%)

# Extreme Groups:
# Most Right-Skewed: Group {np.argmax(skewness_values)+1} (Range: {group_ranges[np.argmax(skewness_values)]}), Skewness = {np.max(skewness_values):.2f}
# Most Left-Skewed: Group {np.argmin(skewness_values)+1} (Range: {group_ranges[np.argmin(skewness_values)]}), Skewness = {np.min(skewness_values):.2f}
# """)

# # 创建画布
# plt.figure(figsize=(15, 5))

# # --- 子图1: Token数量折线图（仅正常样本）---
# plt.subplot(1, 2, 1)
# plt.plot(token_counts, color='steelblue', alpha=0.7, marker='o', markersize=3)
# plt.axhline(mean_tokens, color='crimson', linestyle='--', label=f'Mean: {mean_tokens:.1f}')
# plt.axhline(median_tokens, color='green', linestyle=':', label=f'Median: {median_tokens}')
# plt.xlabel('Sample Index')
# plt.ylabel('Generated Tokens')
# plt.title('Token Count Trend (Normal Samples Only)')
# plt.grid(True, alpha=0.3)
# plt.legend()

# # --- 子图2: Token频率分布直方图 ---
# plt.subplot(1, 2, 2)
# plt.hist(token_counts, bins=50, color='skyblue', edgecolor='navy')
# plt.xlabel('Generated Tokens')
# plt.ylabel('Frequency')
# plt.title('Token Count Distribution\n(Excluded {} Abnormal Cases)'.format(abnormal_count))
# plt.grid(True, alpha=0.2)

# plt.tight_layout()
# plt.savefig('token_analysis_filtered.png', dpi=300)
# plt.close()  # 避免在非交互环境下显示

# # 打印关键统计量
# print(f"""
# === Token Analysis Report ===
# Valid Samples: {len(token_counts)}
# Excluded Abnormal Samples: {abnormal_count}
# Mean Tokens: {mean_tokens:.1f}
# Median Tokens: {median_tokens}
# Most Common Values: {token_freq.most_common(5)}
# Token Range: [{min(token_counts)}, {max(token_counts)}]
# """)