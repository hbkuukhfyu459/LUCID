import os
import pandas as pd
import numpy as np
import glob
import cv2
from skimage import io, measure
import imageio.v3 as iio

def get_marker_cell_ind(root_path, marker_cell_file_path):

    marker_cell_df = pd.read_excel(marker_cell_file_path)
    file_names = marker_cell_df['img_name'].values
    file_names = np.unique(file_names)

    for file_name in file_names:
        if os.path.exists(os.path.join(root_path, 'negative', file_name)):
            temp_root = os.path.join(root_path, 'negative')
        elif os.path.exists(os.path.join(root_path, 'positive', file_name)):
            temp_root = os.path.join(root_path, 'positive')
        else:
            print(f"Warning: {file_name} not found in either 'negative' or 'positive' directories.")
            continue

        temp_df = pd.read_excel(os.path.join(temp_root, file_name))
        temp_marker_cell_df = marker_cell_df[marker_cell_df['img_name'] == file_name].iloc[:, -2:]  # Assuming 'img_name' is the first column and 'prob' is the second column
        temp_df = pd.concat([temp_df, temp_marker_cell_df.reset_index(drop=True)], axis=1)

        folder_name = os.path.splitext(file_name)[0].replace("all feature merge", "")
        folder_path = os.path.join(temp_root, folder_name)

        temp_save_root = os.path.join(folder_path, 'marker_cell')
        if not os.path.exists(temp_save_root):
            os.makedirs(temp_save_root)
        
        temp_df.to_excel(os.path.join(temp_save_root, file_name), index=False)

def marker_cell_counter(root_path, marker_cell_threshold=0.1, 
                        resize_factor=1.0, linewidth=3, linewidth_core=1, min_alpha=0.4):
    """
    计算 marker cell 并将识别结果（带有透明度渐变的轮廓）绘制并保存。
    
    参数:
        root_path: 根目录路径
        marker_cell_threshold: 判定为 marker cell 的概率阈值
        resize_factor: 图像缩放比例 (如 0.5 缩小一半，2.0 放大一倍)
        linewidth: 轮廓的整体最大线粗 (外边缘)
        linewidth_core: 核心高亮区域的线粗 (完全不透明的中心线)
        min_alpha: 最外边缘的透明度 (0.0 完全透明 ~ 1.0 完全不透明)
    """
    
    # ==================================================
    # 【内部辅助函数】：实现多层轮廓透明度渐变的绘制
    # ==================================================
    def apply_gradient_polylines(image, polys, color_bgr, lw, lw_core, min_a):
        if not polys:
            return image

        lw = max(lw, lw_core)
        thicknesses = []
        cur_w = lw
        while cur_w > lw_core:
            thicknesses.append(cur_w)
            cur_w -= 2
        if lw_core not in thicknesses:
            thicknesses.append(lw_core)
        thicknesses.sort()

        master_alpha = np.zeros(image.shape[:2], dtype=np.float32)

        for w in thicknesses:
            current_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.polylines(current_mask, polys, isClosed=True, color=255, thickness=w)

            if lw == lw_core:
                alpha = 1.0
            else:
                alpha = 1.0 - (1.0 - min_a) * ((w - lw_core) / (lw - lw_core))

            update_mask = (current_mask > 0) & (master_alpha == 0)
            master_alpha[update_mask] = alpha

        alpha_3d = np.expand_dims(master_alpha, axis=-1)
        color_layer = np.empty(image.shape, dtype=np.float32)
        color_layer[:] = color_bgr

        blended = image.astype(np.float32) * (1 - alpha_3d) + color_layer * alpha_3d
        return blended.astype(np.uint8)
    
    # ==================================================
    # 主流程代码
    # ==================================================
    folder_paths = glob.glob(os.path.join(root_path, '*', '*', 'marker_cell'))

    for folder_path in folder_paths:
        excel_files = glob.glob(os.path.join(folder_path, '*.xlsx'))
        if not excel_files:
            continue
            
        excel_file = excel_files[0]
        df = pd.read_excel(excel_file)
        temp_root = os.path.dirname(excel_file)
        
        # 创建用于保存绘制结果的文件夹
        save_path = temp_root
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        file_names = df['fig_name'].values
        file_names = np.unique(file_names)
        
        for file_name in file_names:
            print(f"[*] 正在处理图像: {file_name}")
            temp_df = df[df['fig_name'] == file_name]

            temp_label = temp_df['cell_number'].values
            temp_prob = temp_df['prob'].values
            
            # 读取原图
            img_path = os.path.join(os.path.dirname(temp_root), '8bit image', file_name + '.tif')
            # img_path = os.path.join(os.path.dirname(temp_root), '8bit_masked', file_name + '.tif')
            temp_image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if temp_image is None:
                print(f"    - 找不到图像 {img_path}，跳过。")
                continue
                
            # 将灰度图转换为 BGR 彩色图，以便绘制彩色轮廓
            temp_image_bgr = cv2.cvtColor(temp_image, cv2.COLOR_GRAY2BGR)
            
            # 图像缩放
            if resize_factor != 1.0:
                temp_image_bgr = cv2.resize(temp_image_bgr, None, fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_CUBIC)

            # 读取掩膜 mask (使用 skimage.io 防止 cv2 灰度模式截断 >255 的细胞ID)
            mask_path = os.path.join(os.path.dirname(temp_root), 'cell mask', file_name + '.tif')
            temp_mask = iio.imread(mask_path)
            
            # 判断是否为 marker cell
            temp_is_marker = np.where(temp_prob > marker_cell_threshold, 1, 0)
            
            marker_polys = []
            non_marker_polys = []
            
            # 遍历当前表格中的每一个细胞，提取轮廓
            for cell_id, is_marker in zip(temp_label, temp_is_marker):
                # 获取当前细胞的二值掩码
                cell_mask = (temp_mask == cell_id)
                # 提取轮廓
                contours = measure.find_contours(cell_mask, 0.5)
                
                for contour in contours:
                    # skimage 返回的是 (row, col)，opencv 需要的是 (x, y)，所以需要 flip
                    pts = np.flip(contour, axis=1)
                    if resize_factor != 1.0:
                        pts = pts * resize_factor
                    pts = pts.astype(np.int32).reshape((-1, 1, 2))
                    
                    if is_marker == 1:
                        marker_polys.append(pts)
                    else:
                        non_marker_polys.append(pts)
                        
            # ==========================================
            # 执行渐变绘制
            # ==========================================
            color_cyan = (255, 0, 0)  # BGR格式: 青色 (非 Marker)
            color_red = (58, 197, 255)     # BGR格式: 红色 (Marker)

            # 优先画非 Marker，再画 Marker（防止重要细胞被遮挡）
            temp_image_bgr = apply_gradient_polylines(
                temp_image_bgr, non_marker_polys, color_cyan,
                lw=linewidth, lw_core=linewidth_core, min_a=min_alpha
            )

            temp_image_bgr = apply_gradient_polylines(
                temp_image_bgr, marker_polys, color_red,
                lw=linewidth, lw_core=linewidth_core, min_a=min_alpha
            )

            # ==========================================
            # 保存结果
            # ==========================================
            save_name = os.path.join(save_path, f"{file_name}_marker_plot.png")
            cv2.imwrite(save_name, temp_image_bgr)
            print(f"    - 结果已保存至: {save_name}")

    
def marker_cell_counter_1(root_path, marker_cell_threshold=0.1, 
                    resize_factor=1.0, linewidth=3, linewidth_core=1, min_alpha=0.4,
                    show_prob=True, prob_only_marker=True, font_scale=0.4, text_color=(255, 255, 255)):
    """
    计算 marker cell 并将识别结果（带有透明度渐变的轮廓及概率数值）绘制并保存。

    参数:
        root_path: 根目录路径
        marker_cell_threshold: 判定为 marker cell 的概率阈值
        resize_factor: 图像缩放比例 (如 0.5 缩小一半，2.0 放大一倍)
        linewidth: 轮廓的整体最大线粗 (外边缘)
        linewidth_core: 核心高亮区域的线粗 (完全不透明的中心线)
        min_alpha: 最外边缘的透明度 (0.0 完全透明 ~ 1.0 完全不透明)
        show_prob: 是否在图像上标注概率数值 (默认 True)
        prob_only_marker: 是否仅对 Marker Cell 显示概率 (True: 仅显示Marker; False: 显示所有细胞)
        font_scale: 概率文本的字体大小比例 (默认 0.4)
        text_color: 概率文本的前景色 (BGR格式，默认纯白 (255, 255, 255))
    """

    # ==================================================
    # 【内部辅助函数】：实现多层轮廓透明度渐变的绘制
    # ==================================================
    def apply_gradient_polylines(image, polys, color_bgr, lw, lw_core, min_a):
        if not polys:
            return image

        lw = max(lw, lw_core)
        thicknesses = []
        cur_w = lw
        while cur_w > lw_core:
            thicknesses.append(cur_w)
            cur_w -= 2
        if lw_core not in thicknesses:
            thicknesses.append(lw_core)
        thicknesses.sort()

        master_alpha = np.zeros(image.shape[:2], dtype=np.float32)

        for w in thicknesses:
            current_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.polylines(current_mask, polys, isClosed=True, color=255, thickness=w)

            if lw == lw_core:
                alpha = 1.0
            else:
                alpha = 1.0 - (1.0 - min_a) * ((w - lw_core) / (lw - lw_core))

            update_mask = (current_mask > 0) & (master_alpha == 0)
            master_alpha[update_mask] = alpha

        alpha_3d = np.expand_dims(master_alpha, axis=-1)
        color_layer = np.empty(image.shape, dtype=np.float32)
        color_layer[:] = color_bgr

        blended = image.astype(np.float32) * (1 - alpha_3d) + color_layer * alpha_3d
        return blended.astype(np.uint8)

    # ==================================================
    # 主流程代码
    # ==================================================
    folder_paths = glob.glob(os.path.join(root_path, '*', '*', 'marker_cell'))

    for folder_path in folder_paths:
        excel_files = glob.glob(os.path.join(folder_path, '*.xlsx'))
        if not excel_files:
            continue
            
        excel_file = excel_files[0]
        df = pd.read_excel(excel_file)
        temp_root = os.path.dirname(excel_file)
        
        # 创建用于保存绘制结果的文件夹
        save_path = temp_root + '_with_prob'
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        file_names = df['fig_name'].values
        file_names = np.unique(file_names)
        
        for file_name in file_names:
            print(f"[*] 正在处理图像: {file_name}")
            temp_df = df[df['fig_name'] == file_name]

            temp_label = temp_df['cell_number'].values
            temp_prob = temp_df['prob'].values
            
            # 读取原图
            img_path = os.path.join(os.path.dirname(temp_root), '8bit_masked', file_name + '.tif')
            temp_image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if temp_image is None:
                print(f"    - 找不到图像 {img_path}，跳过。")
                continue
                
            # 将灰度图转换为 BGR 彩色图，以便绘制彩色轮廓
            temp_image_bgr = cv2.cvtColor(temp_image, cv2.COLOR_GRAY2BGR)
            
            # 图像缩放
            if resize_factor != 1.0:
                temp_image_bgr = cv2.resize(temp_image_bgr, None, fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_CUBIC)

            # 读取掩膜 mask (使用 skimage.io / iio 读取，防止 cv2 截断 >255 的细胞ID)
            mask_path = os.path.join(os.path.dirname(temp_root), 'cell mask', file_name + '.tif')
            temp_mask = iio.imread(mask_path)
            
            # 判断是否为 marker cell
            temp_is_marker = np.where(temp_prob > marker_cell_threshold, 1, 0)
            
            marker_polys = []
            non_marker_polys = []
            text_info_list = []  # 保存概率文本的坐标和内容
            
            # 遍历当前表格中的每一个细胞，提取轮廓及计算质心
            for cell_id, prob, is_marker in zip(temp_label, temp_prob, temp_is_marker):
                # 获取当前细胞的二值掩码
                cell_mask = (temp_mask == cell_id)
                
                # 1. 提取轮廓
                contours = measure.find_contours(cell_mask, 0.5)
                for contour in contours:
                    pts = np.flip(contour, axis=1)
                    if resize_factor != 1.0:
                        pts = pts * resize_factor
                    pts = pts.astype(np.int32).reshape((-1, 1, 2))
                    
                    if is_marker == 1:
                        marker_polys.append(pts)
                    else:
                        non_marker_polys.append(pts)
                
                # 2. 计算质心并收集文本绘制信息
                if show_prob and (not prob_only_marker or is_marker == 1):
                    y_indices, x_indices = np.where(cell_mask)
                    if len(x_indices) > 0 and len(y_indices) > 0:
                        cx = int(np.mean(x_indices) * resize_factor)
                        cy = int(np.mean(y_indices) * resize_factor)
                        prob_text = f"{prob:.3f}"
                        text_info_list.append((prob_text, (cx, cy)))

            # ==========================================
            # 执行渐变轮廓绘制
            # ==========================================
            color_cyan = (255, 0, 0)      # BGR格式: 青色 (非 Marker)
            color_red = (58, 197, 255)    # BGR格式: 红色 (Marker)

            # 优先画非 Marker，再画 Marker（防止重要细胞被遮挡）
            temp_image_bgr = apply_gradient_polylines(
                temp_image_bgr, non_marker_polys, color_cyan,
                lw=linewidth, lw_core=linewidth_core, min_a=min_alpha
            )

            temp_image_bgr = apply_gradient_polylines(
                temp_image_bgr, marker_polys, color_red,
                lw=linewidth, lw_core=linewidth_core, min_a=min_alpha
            )

            # ==========================================
            # 执行概率文本绘制 (最后绘制，防止被轮廓覆盖)
            # ==========================================
            if show_prob:
                for text, (cx, cy) in text_info_list:
                    # 获取文本尺寸，计算偏移使文字水平/垂直居中在质心
                    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    text_x = cx - text_w // 2
                    text_y = cy + text_h // 2
                    
                    # 黑色底色描边 (增加对比度，防止与背景混淆)
                    cv2.putText(temp_image_bgr, text, (text_x, text_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
                    # 前景文字
                    cv2.putText(temp_image_bgr, text, (text_x, text_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA)

            # ==========================================
            # 保存结果
            # ==========================================
            save_name = os.path.join(save_path, f"{file_name}_marker_plot.png")
            cv2.imwrite(save_name, temp_image_bgr)
            print(f"    - 结果已保存至: {save_name}")




if __name__ == "__main__":
    root_path = "./data"
    # marker_cell_file_path = "./data/PCA_with_RawData/feature_with_marker_cell/original_1.all_feat_PCAwithPositive_mil_with_marker_cell.xlsx"

    # get_marker_cell_ind(root_path, marker_cell_file_path)

    marker_cell_counter(root_path, marker_cell_threshold=0.01,)


