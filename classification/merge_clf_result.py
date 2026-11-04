import os
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix

def find_files_with_keyword(root_path, keyword, end_with):
    """
    search for all files that contains the keyword and the end_with within the root path and its subfolders.
    :param root_path: str
    :param keyword: str
    :param end_with: str
    :return: List of all matched file paths
    """
    matching_files_path = []
    # 遍历当前文件夹及其所有子文件夹
    for root, dirs, files in os.walk(root_path):
        for file_name in files:  # 检查每个子文件夹的名称
            if keyword in file_name and file_name.endswith(end_with):
                full_path = os.path.join(root, file_name)
                matching_files_path.append(full_path)
    return matching_files_path

def run(root_path):
    matching_files_path = find_files_with_keyword(root_path=root_path, keyword='ROC_curve', end_with='.png')
    
    # 建立一个列表用于保存所有文件夹的汇总指标
    metrics_summary = []
    
    for file_path in matching_files_path:
        dir_path = os.path.dirname(file_path)
        
        # 获取并记录当前的相对路径
        relative_path = os.path.relpath(dir_path, root_path)
        
        mil_prob_files = glob.glob(os.path.join(dir_path, 'MIL_prob*.xlsx'))

        if len(mil_prob_files) != 80:
            print(f"Folder:{relative_path}, file num is not 80")
            continue
        
        label = []
        prob_list = []
        
        for i in range(80):
            if i < 54:
                label.append(0)
            else:
                label.append(1)
            
            # 修正：从 dir_path 读取，而不是 root_path
            prob_df = pd.read_excel(os.path.join(dir_path, f"MIL_prob{i}.xlsx"))
            prob_values = prob_df.iloc[:, 1].values 

            prob_sorted = np.sort(prob_values)
            
            # 计算 Top-1, Top-3, Top-5 均值
            # Python 的切片 [-N:] 在数组长度不足 N 时会自动取整个数组，因此十分安全
            top1 = np.mean(prob_sorted[-1:])
            top3 = np.mean(prob_sorted[-3:])
            top5 = np.mean(prob_sorted[-5:])
            
            prob_list.append((top1, top3, top5))
        
        prob_list = np.array(prob_list)
        label = np.array(label)

        # 准备记录当前目录的计算结果
        folder_metrics = {'Relative_Path': relative_path}
        k_names = ['Top_1', 'Top_3', 'Top_5']

        # 修正：循环范围应当是特征的数量（即3个不同的 Top-K 策略）
        for i in range(prob_list.shape[1]):
            current_probs = prob_list[:, i]
            k_name = k_names[i]
            
            # 1. 计算 AUC
            auc_value = roc_auc_score(label, current_probs)
            
            # 2. 利用 ROC 曲线计算出的所有阈值寻找最佳的 Accuracy
            fpr, tpr, thresholds = roc_curve(label, current_probs)
            
            best_acc = 0.0
            best_thresh = 0.0

            sen = 0.0
            spec = 0.0
            
            for thresh in thresholds:
                # 当预测概率 >= 阈值时为正类(1)，否则为负类(0)
                preds = (current_probs >= thresh).astype(int)
                acc = accuracy_score(label, preds)
                
                # 更新最佳 ACC 与对应的阈值
                if acc > best_acc:
                    best_acc = acc
                    best_thresh = thresh

                    tn, fp, fn, tp = confusion_matrix(label, preds).ravel()
    
                    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0 # 灵敏度 (Sensitivity/Recall)
                    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0 # 特异度 (Specificity)
            
            # 将该 Top-K 对应的指标保存入字典
            folder_metrics[f'{k_name}_AUC'] = auc_value
            folder_metrics[f'{k_name}_Best_ACC'] = best_acc
            folder_metrics[f'{k_name}_Sensitivity'] = sen
            folder_metrics[f'{k_name}_Specificity'] = spec
            folder_metrics[f'{k_name}_Threshold'] = best_thresh

        # 将当前文件夹结果加入汇总列表
        metrics_summary.append(folder_metrics)
        
        # 终端进度打印
        print(f"Processed: {relative_path}")

    # 将汇总结果转化为 DataFrame 并返回，便于后续打印或保存
    final_df = pd.DataFrame(metrics_summary)
    return final_df

if __name__ == '__main__':
    # 示例调用方法：
    result_df = run("./data/PCA_with_RawData")
    # print(result_df)
    # 还可以将其一键导出为独立的数据表
    result_df.to_excel("./data/PCA_with_RawData/TopK_Metrics_Summary.xlsx", index=False)
    pass