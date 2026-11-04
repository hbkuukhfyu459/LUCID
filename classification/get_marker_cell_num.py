import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc


def get_marker_cell_num(root_path, marker_cell_threshold=0.01):
    label = []
    prob_list = []            # 每个患者的 max 概率（max 池化）
    cell_records = []         # 用于保存每个细胞的明细
    patient_ids = []          # 患者标识
    marker_cells = []
    sum_cells = []

    for i in range(80):
        # 患者标签：前54个为0，后26个为1
        if i < 54:
            label.append(0)
        else:
            label.append(1)
        
        # 读取细胞概率
        file_path = os.path.join(root_path, f"MIL_prob{i}.xlsx")
        prob = pd.read_excel(file_path).iloc[:, 1]
        prob_arr = np.array(prob)
        
        # 患者级别概率：max 池化（原代码取排序后最后一个元素，即最大值）
        max_prob = np.max(prob_arr)
        prob_list.append(max_prob)
        patient_ids.append(f"MIL_prob{i}")
        marker_cells.append(np.sum(prob_arr > marker_cell_threshold))
        sum_cells.append(len(prob_arr))

        # 记录每个细胞的明细
        for p in prob_arr:
            cell_records.append({
                'filename': f"MIL_prob{i}",
                'prob': p,
                'marker_cell': 1 if p > marker_cell_threshold else 0
            })

        # 打印中间信息（保留原逻辑）
        print(i, np.sum(prob_arr > marker_cell_threshold), np.max(prob_arr))

    # ------------------- 患者级别预测与指标 -------------------
    thred = 0.89
    y_pred = (np.array(prob_list) >= thred).astype(int)

    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(label, y_pred).ravel()

    acc = accuracy_score(label, y_pred)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    # ROC / AUC
    fpr, tpr, thresholds = roc_curve(label, prob_list)
    roc_auc = auc(fpr, tpr)

    print("ACC", acc)
    print("Sensitivity", sensitivity)
    print("Specificity", specificity)
    print("PPV", ppv)
    print("NPV", npv)
    print("AUC:", roc_auc)

    # ------------------- 保存 Excel（三个 Sheet） -------------------
    # Sheet 1：细胞明细
    df_cells = pd.DataFrame(cell_records)  # 列: filename, prob, marker_cell

    # Sheet 2：患者概率（max 池化）
    df_patient = pd.DataFrame({
        'patient_id': patient_ids,
        'max_prob': prob_list,
        'sum_cell_count': sum_cells,
        'marker_cell_count': marker_cells,
        'marker_cell_ratio': np.array(marker_cells) / np.array(sum_cells),
        'true_label': label,
        'pred_label': y_pred
    })

    # Sheet 3：评估指标
    df_metrics = pd.DataFrame({
        'Metric': ['Threshold', 'AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV'],
        'Value': [thred, roc_auc, acc, sensitivity, specificity, ppv, npv]
    })

    df_roc = pd.DataFrame({
        '1-Specificity': fpr,   # 即 FPR
        'Sensitivity': tpr      # 即 TPR
    })

    output_path = os.path.join(os.path.dirname(root_path), os.path.basename(root_path) + '_marker_cell_analysis.xlsx')
    with pd.ExcelWriter(output_path) as writer:
        df_cells.to_excel(writer, sheet_name='Cell_Probabilities', index=False)
        df_patient.to_excel(writer, sheet_name='Patient_Probabilities', index=False)
        df_metrics.to_excel(writer, sheet_name='Metrics', index=False)
        df_roc.to_excel(writer, sheet_name='ROC_Curve', index=False) 

    print(f"结果已保存至：{output_path}")
    

# get_marker_cell_num("./data/example_mil")
root_path = "./data/PCA_with_RawData/k_5initLabel_12_StandardScaler_True/params-200-0.04-10"
for subfolder in os.listdir(root_path):
    subfolder_path = os.path.join(root_path, subfolder)
    if os.path.isdir(subfolder_path):
        get_marker_cell_num(subfolder_path)
