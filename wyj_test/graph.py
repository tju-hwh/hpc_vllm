import re
import matplotlib.pyplot as plt
import numpy as np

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
    
    # 绘制直方图
    plt.figure(figsize=(10, 6))
    plt.hist(processed_numbers, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Generated Tokens')
    plt.ylabel('Frequency')
    plt.title('Distribution of Generated Tokens (8192 samples limited to 1)')
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息
    plt.text(0.02, 0.98, f'Total samples: {len(processed_numbers)}\n'
                        f'Mean: {np.mean(processed_numbers):.2f}\n'
                        f'Max: {max(processed_numbers)}\n'
                        f'Min: {min(processed_numbers)}\n'
                        f'8192 samples: {1 if has_8192 else 0}', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 特别标记8192的位置（如果存在）
    if has_8192:
        plt.axvline(x=8192, color='red', linestyle='--', alpha=0.8, linewidth=2)
        plt.text(8192, plt.ylim()[1]*0.8, '8192 (limited to 1 sample)', 
                rotation=90, verticalalignment='top', fontsize=10, color='red', weight='bold')
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    plt.savefig('distribution.png', dpi=300, bbox_inches='tight')
    print("图片已保存为 distribution.png")
    
    plt.show()
    
    # 打印基本统计信息
    print(f"\n=== 处理后的统计信息 ===")
    print(f"数据点数量: {len(processed_numbers)} 个")
    print(f"平均值: {np.mean(processed_numbers):.2f}")
    print(f"最大值: {max(processed_numbers)}")
    print(f"最小值: {min(processed_numbers)}")
    print(f"中位数: {np.median(processed_numbers)}")
    print(f"标准差: {np.std(processed_numbers):.2f}")
    
    # 统计8192的情况
    original_8192_count = numbers.count(8192)
    print(f"原始8192样本数: {original_8192_count}")
    print(f"处理后8192样本数: {1 if has_8192 else 0}")