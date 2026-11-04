import pandas as pd
import numpy as np
import os
import glob
from scipy.stats import mannwhitneyu

def get_marker_cell_feature(marker_cell_file_path, save_root, marker_cell_threshold=0.01):
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    
    df = pd.read_excel(marker_cell_file_path)
    df['marker_cell'] = (df['prob'] > marker_cell_threshold).astype(int)
    feature_names = list(df.columns)[5:26]  # 根据需要调整列索引
    
    neg_df = df[df['case_label'] == 0]
    pos_df = df[df['case_label'] == 1]
    non_marker_neg = neg_df[neg_df['marker_cell'] == 0]
    non_marker_pos = pos_df[pos_df['marker_cell'] == 0]
    marker_neg = neg_df[neg_df['marker_cell'] == 1]
    marker_pos = pos_df[pos_df['marker_cell'] == 1]
    
    for feature_name in feature_names:
        # 提取各组数据并去除缺失值
        data_non_marker_neg = non_marker_neg[feature_name].dropna()
        data_marker_neg = marker_neg[feature_name].dropna()
        data_non_marker_pos = non_marker_pos[feature_name].dropna()
        data_marker_pos = marker_pos[feature_name].dropna()
        
        # ----- 准备 Data sheet -----
        temp = pd.DataFrame({
            'non_marker_neg': data_non_marker_neg.reset_index(drop=True),
            'marker_neg': data_marker_neg.reset_index(drop=True),
            'non_marker_pos': data_non_marker_pos.reset_index(drop=True),
            'marker_pos': data_marker_pos.reset_index(drop=True)
        })
        
        # ----- 准备 Mann‑Whitney U 检验结果 sheet -----
        groups = {
            'non_marker_neg': data_non_marker_neg,
            'marker_neg': data_marker_neg,
            'non_marker_pos': data_non_marker_pos,
            'marker_pos': data_marker_pos
        }
        
        # 定义需要比较的组对（可自行增删）
        comparisons = [
            ('non_marker_neg', 'marker_neg'),   # 负类中 Marker 的影响
            ('non_marker_pos', 'marker_pos'),   # 正类中 Marker 的影响
            # 如需标签间比较，可取消下面注释：
            ('non_marker_neg', 'marker_pos'),
            ('marker_neg', 'marker_pos'),
        ]
        
        results = []
        for g1, g2 in comparisons:
            data1 = groups[g1]
            data2 = groups[g2]
            if len(data1) == 0 or len(data2) == 0:
                u_stat, p_val = np.nan, np.nan
            else:
                u_stat, p_val = mannwhitneyu(data1, data2, alternative='two-sided')
            results.append({
                'Group1': g1,
                'Group2': g2,
                'N1': len(data1),
                'Median1': data1.median() if len(data1) > 0 else np.nan,
                'N2': len(data2),
                'Median2': data2.median() if len(data2) > 0 else np.nan,
                'U_statistic': u_stat,
                'P_value': p_val
            })
        results_df = pd.DataFrame(results)
        
        # ----- 保存到 Excel（两个 sheet） -----
        save_path = os.path.join(save_root, f"{feature_name}.xlsx")
        with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
            temp.to_excel(writer, sheet_name='Data', index=False)
            results_df.to_excel(writer, sheet_name='Mann_Whitney', index=False)

def get_patient_feature(file_path, save_root, keyword='MIL_prob', save_name='patient_feature',
                        marker_col='marker_cell', marker_value=1, feature_cols=None):
    """
    读取 Excel，筛选特定 img_name，并将数据按标记分组，保存三个 Sheet：
      - 'non_marker' : 非标记细胞的所有行
      - 'marker'     : 标记细胞的所有行
      - 'mann_whitney' : 每个数值特征的 Mann-Whitney U 检验结果

    Parameters
    ----------
    file_path : str
        输入 Excel 文件路径
    save_root : str
        输出目录
    keyword : str or list
        用于筛选 img_name 的关键词（原参数）
    save_name : str
        输出文件名（不含扩展名）
    marker_col : str
        标记列名（例如 'cell_type', 'label'），必须提供以区分两组
    marker_value : object
        标记列中代表“标记细胞”的值（例如 'marker', 1, True）
    feature_cols : list, optional
        需要检验的特征列名列表。若为 None，则自动选取所有数值型列（排除 marker_col 和 img_name）
    """
    # 创建保存目录
    os.makedirs(save_root, exist_ok=True)

    # 读取数据
    df = pd.read_excel(file_path)

    # ----- 原筛选逻辑：按 img_name 过滤 -----
    names = np.unique(df['img_name'])
    if isinstance(keyword, list):
        selected_names = []
        for k in keyword:
            selected_names.extend([n for n in names if k in n])
    else:
        selected_names = [n for n in names if keyword in n]

    # 筛选后的数据
    filtered = df[df['img_name'].isin(selected_names)].copy()

    # 若没有提供分组信息，则只保存原数据（兼容原功能）
    if marker_col is None or marker_value is None:
        print("警告：未提供 marker_col 或 marker_value，仅保存原始筛选数据（单 Sheet）。")
        filtered.to_excel(os.path.join(save_root, save_name + '.xlsx'), index=False)
        return

    # ----- 按标记列分组 -----
    marker_df = filtered[filtered[marker_col] == marker_value]
    non_marker_df = filtered[filtered[marker_col] != marker_value]

    # 检查分组是否为空
    if marker_df.empty or non_marker_df.empty:
        raise ValueError("分组后出现空 DataFrame，请检查 marker_col 和 marker_value 是否正确。")

    # ----- 准备特征列（用于 Mann-Whitney U test）-----
    # 默认使用所有数值型列，排除标识列（img_name）和分组列（marker_col）
    if feature_cols is None:
        # 找出数值型列
        numeric_cols = filtered.select_dtypes(include=[np.number]).columns.tolist()
        # 排除 img_name（通常不是数值）和 marker_col（可能为数值但作为分组用）
        exclude = ['img_name', marker_col]
        feature_cols = [col for col in numeric_cols if col not in exclude]

    if not feature_cols:
        print("警告：未找到可用的数值特征列，跳过 Mann-Whitney U 检验。")
        stat_df = pd.DataFrame(columns=['feature', 'statistic', 'p_value'])
    else:
        # ----- 执行 Mann-Whitney U 检验 -----
        results = []
        for col in feature_cols:
            # 提取两组数据，去除缺失值
            marker_vals = marker_df[col].dropna()
            non_marker_vals = non_marker_df[col].dropna()
            if len(marker_vals) == 0 or len(non_marker_vals) == 0:
                results.append([col, np.nan, np.nan])
                continue
            try:
                stat, p = mannwhitneyu(non_marker_vals, marker_vals, alternative='two-sided')
                results.append([col, stat, p])
            except Exception as e:
                print(f"特征 {col} 检验失败: {e}")
                results.append([col, np.nan, np.nan])

        stat_df = pd.DataFrame(results, columns=['feature', 'statistic', 'p_value'])

    # ----- 保存三个 Sheet 到同一个 Excel 文件 -----
    out_path = os.path.join(save_root, save_name + '.xlsx')
    with pd.ExcelWriter(out_path) as writer:
        non_marker_df.to_excel(writer, sheet_name='non_marker', index=False)
        marker_df.to_excel(writer, sheet_name='marker', index=False)
        stat_df.to_excel(writer, sheet_name='mann_whitney', index=False)

    print(f"结果已保存至：{out_path}")
    print(f"  - 非标记细胞数：{len(non_marker_df)}")
    print(f"  - 标记细胞数：{len(marker_df)}")
    print(f"  - 检验特征数：{len(feature_cols)}")

if __name__ == "__main__":
    # root_path = './data/PCA_with_RawData/feature_with_marker_cell'
    # save_root = os.path.join(root_path, 'marker_cell_feature')
    # get_marker_cell_feature(os.path.join(root_path, 'original_1.all_feat_PCAwithPositive_mil_with_marker_cell.xlsx'), save_root)


    file_path = './data/PCA_with_RawData/feature_with_marker_cell/original_1.all_feat_PCAwithPositive_mil_with_marker_cell.xlsx'
    save_root = 'C:/Users/dell/Desktop/LJL/BC article/BC_LUCID_fig_final汇总/fig_S10/LJL'
    get_patient_feature(file_path, save_root, 'Cystitis01', "original_Non-BC#42(Cystitis01)")
