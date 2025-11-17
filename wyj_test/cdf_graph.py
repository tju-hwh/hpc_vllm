import re
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# 设置全局字体大小
plt.rcParams.update({
    'font.size': 6,           # 基本字体大小
    'axes.titlesize': 8,      # 坐标轴标题大小
    'axes.labelsize': 8,      # 坐标轴标签大小
    'xtick.labelsize': 6,     # x轴刻度标签大小
    'ytick.labelsize': 6,     # y轴刻度标签大小
    'legend.fontsize': 6,     # 图例字体大小
})

# 读取文件并提取数字
numbers = []
with open('0930_test1.txt', 'r') as file:
    for line in file:
        if 'Generated tokens=' in line:
            # 使用正则表达式提取数字
            match = re.search(r'Generated tokens=(\d+)', line)
            if match:
                numbers.append(int(match.group(1)))

# 检查是否提取到数据
if not numbers:
    print("未找到包含'Generated tokens='的行")
else:
    # 处理数据：将8192的个数强制设为1
    processed_numbers = []
    has_8192 = False
    
    for num in numbers:
        if num == 8192:
            if not has_8192:  # 如果是第一个8192，则保留
                processed_numbers.append(num)
                has_8192 = True
            # 其他8192被忽略
        else:
            processed_numbers.append(num)
    
    print(f"原始数据点: {len(numbers)} 个")
    print(f"处理后的数据点: {len(processed_numbers)} 个")
    print(f"移除的8192样本数: {numbers.count(8192) - (1 if has_8192 else 0)} 个")
    
    # 对处理后的数据进行排序
    sorted_data = np.sort(processed_numbers)
    
    # 计算CDF值
    cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    
    # 绘制CDF图 - 使用更大的图像尺寸
    plt.figure(figsize=(3, 2))
    plt.plot(sorted_data, cdf, linewidth=3.0, color='steelblue')
    plt.xlabel('Response Length(tokens)', fontsize=10)  # 增大坐标轴标签
    plt.ylabel('CDF', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # 设置y轴为百分比格式
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
    
    # 增大坐标轴刻度标签
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    
    # 添加一些关键百分位数的参考线
    percentiles = [75, 90, 95, 99]
    for p in percentiles:
        value = int(np.percentile(processed_numbers, p))
        plt.axvline(x=value, color='red', linestyle='--', alpha=0.7, linewidth=2)
        offset = 80
        plt.text(value+offset, 0.05, f'P{p}: {value}', rotation=90, 
                verticalalignment='bottom', fontsize=8, fontweight='bold')  # 增大标注文字
    
    # 特别标记8192的位置（如果存在）
    # if has_8192:
    #     plt.axvline(x=8192, color='green', linestyle='-', alpha=0.8, linewidth=3)
    #     plt.text(8192, 0.5, '8192 (max length)', rotation=90, 
    #             verticalalignment='center', fontsize=18, color='green', fontweight='bold')  # 增大文字
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    plt.savefig('distribution_CDF.png', dpi=300, bbox_inches='tight')
    print("CDF图已保存为 distribution_CDF.png")
    
    plt.show()
    
    # 打印详细统计信息
    print(f"\n=== 详细统计信息 ===")
    print(f"处理后的数据点: {len(processed_numbers)} 个")
    print(f"平均值: {np.mean(processed_numbers):.2f}")
    print(f"中位数: {np.median(processed_numbers)}")
    print(f"标准差: {np.std(processed_numbers):.2f}")
    for p in [25, 50, 75, 90, 95, 99]:
        print(f"{p}% 分位数: {np.percentile(processed_numbers, p)}")
    
    # 统计8192的情况
    original_8192_count = numbers.count(8192)
    print(f"原始8192样本数: {original_8192_count}")
    print(f"处理后8192样本数: {1 if has_8192 else 0}")