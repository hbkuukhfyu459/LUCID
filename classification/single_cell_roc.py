import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

path = "./data/PCA_with_RawData/feature_with_marker_cell/original_1.all_feat_PCAwithPositive_mil_with_marker_cell.xlsx"

df = pd.read_excel(path)
x = df['prob'].values
y = df['case_label'].values.astype(int)
weighted_ = np.ones_like(y)  # 权重数组，所有样本权重相同
weighted_[y == 1] = np.sum(y == 0)
weighted_[y == 0] =  np.sum(y == 1)
fpr, tpr, thresholds = roc_curve(y, x, pos_label=1)

thresholds_range = np.arange(0.00, 1.01, 0.01)  # 从0.00到1.00，步长0.01

# ---------- 2. 计算每个阈值下的约登指数 ----------
youden_indices = []
tpr_list = []
fpr_list = []

for th in thresholds_range:
    y_pred = (x >= th).astype(int)
    
    # 注意：必须传入 sample_weight，与 ROC 的权重保持一致
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    
    # 计算加权后的 TPR（敏感度）和 FPR（1-特异度）
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    youden = tpr - fpr
    youden_indices.append(youden)
    tpr_list.append(tpr)
    fpr_list.append(fpr)

# ---------- 3. 找到最大约登指数对应的最佳阈值 ----------
max_youden_idx = np.argmax(youden_indices)
best_threshold = thresholds_range[max_youden_idx]
best_youden = youden_indices[max_youden_idx]
best_tpr = tpr_list[max_youden_idx]
best_fpr = fpr_list[max_youden_idx]

print(f"最佳阈值（两位小数）: {best_threshold:.2f}")
print(f"最大约登指数: {best_youden:.4f}")
print(f"对应 TPR: {best_tpr:.4f}, FPR: {best_fpr:.4f}")

# ---------- 4. 绘制“阈值 - 约登指数”曲线 ----------
plt.figure(figsize=(10, 6))

# 主曲线
plt.plot(thresholds_range, youden_indices, color='blue', lw=2, 
         label="Youden's Index (TPR - FPR)")

# 添加辅助参考线（y=0 和 最大值点）
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='Baseline (0)')
plt.axvline(x=best_threshold, color='red', linestyle=':', alpha=0.7, 
            label=f'Best Threshold = {best_threshold:.2f}')

# 标注最佳阈值点
plt.scatter(best_threshold, best_youden, color='red', s=120, zorder=5,
            label=f'Max Youden = {best_youden:.4f}')

# 标注文字
plt.annotate(f'({best_threshold:.2f}, {best_youden:.4f})', 
             xy=(best_threshold, best_youden), 
             xytext=(best_threshold + 0.05, best_youden - 0.05),
             arrowprops=dict(arrowstyle='->', color='red'))

# 图表修饰
plt.xlabel('Threshold (Probability Cut-off)', fontsize=12)
plt.ylabel("Youden's Index", fontsize=12)
plt.title('Threshold vs. Youden\'s Index (Weighted Sample)', fontsize=14)
plt.xlim(-0.01, 1.01)
plt.ylim(min(youden_indices) - 0.05, max(youden_indices) + 0.05)
plt.legend(loc='best')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()