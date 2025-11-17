import matplotlib.pyplot as plt
import numpy as np

# 数据准备
gpu1_times = [41.96, 16.35, 70.85, 11.30, 64.17]  # GPU1每轮时间
gpu2_times = [32.27, 27.12, 11.43, 45.45, 8.79]   # GPU2每轮时间
# gpu1_times = [7.79, 11.25, 10.34, 12.98, 46.67]  # GPU1每轮时间
# gpu2_times = [7.80, 11.25, 10.35, 12.98, 47.44]   # GPU2每轮时间

rounds = ['epoch 1', 'epoch 2', 'epoch 3', 'epoch 4', 'epoch 5']

# 创建图形
fig, ax = plt.subplots(figsize=(18, 6))

# 设置y轴位置
y = np.arange(len(rounds))
bar_height = 0.35

# 绘制横向柱状图
bars1 = ax.barh(y - bar_height/2, gpu1_times, bar_height, label='GPU1', color='#1f77b4')
bars2 = ax.barh(y + bar_height/2, gpu2_times, bar_height, label='GPU2', color='#ff7f0e')

# 在每轮最长的柱子上添加竖线
for i, (t1, t2) in enumerate(zip(gpu1_times, gpu2_times)):
    max_time = max(t1, t2)
    if t1 > t2:
        ax.axvline(x=t1, ymin=(i - bar_height)/len(rounds), 
                   ymax=(i + bar_height)/len(rounds), color='red', linestyle='--')
    else:
        ax.axvline(x=t2, ymin=(i + bar_height/2)/len(rounds), 
                   ymax=(i + 1.5*bar_height)/len(rounds), color='red', linestyle='--')

# 添加标签和标题
ax.set_xlabel('Execution Time (seconds)', fontsize=20)
ax.set_title('GPU Execution Time per Epoch', fontsize=20)
ax.set_yticks(y)
ax.set_yticklabels(rounds, fontsize=20)
ax.legend(fontsize=26)

# 在柱子末端显示数值
ax.bar_label(bars1, padding=3, fontsize=16, fmt='%.2f')
ax.bar_label(bars2, padding=3, fontsize=16, fmt='%.2f')

# 调整布局
plt.tight_layout()
plt.savefig('gpu_execution_times.png', dpi=300, bbox_inches='tight')
