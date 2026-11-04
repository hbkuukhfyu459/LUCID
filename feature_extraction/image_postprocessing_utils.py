import sys
import os

sys.path.append("./image_postprocessing")
from image_postprocessing.hole_filling import Hole_Filling
from image_postprocessing.cell_split import Cell_Split
# from image_postprocessing.cell_feature_compute import Cell_Feature_Compute
from image_postprocessing.cell_feature_compute_two_channels import Cell_Feature_Compute_Two_Channels
from image_postprocessing.remove_edge_or_small_cell import Remove_Edge_OR_Small_Cell
import cv2
from PIL import Image
import numpy as np


class Image_Postprocessing_Utils(object):
    def __init__(self,
                 hole_filling_kernel_size=5,
                 cell_split_min_distance=12, cell_split_kernel=11,
                 cell_feature_compute_percentage_lipid=0.2
                 ):
        """
        图像后处理配制类初始化

        # 空洞填充类的初始化参数
        :param hole_filling_kernel_size: 空洞填充的核大小


        # 细胞分离类的初始化参数
        :param cell_split_min_distance: 细胞分离类中最小距离
        :param cell_split_kernel: 细胞分离类中的核大小

        # 单个细胞提取类的初始化参数
        :param single_cell_extract_connectivity: 单个细胞提取类的连接数

        # 细胞特征计算类的初始化参数
        :param cell_feature_compute_percentage_lipid: 细胞特征计算类的脂质占比
        """

        # 细胞填充类初始化
        self.hole_filling = Hole_Filling(kernel_size=hole_filling_kernel_size, debug=False)

        # 细胞分离类初始化
        self.cell_split = Cell_Split(min_distance=cell_split_min_distance, kernel=cell_split_kernel, debug=False)

        # 去除边缘细胞和较小的细胞
        self.remove_edge_or_small_cell = Remove_Edge_OR_Small_Cell()

        # # 细胞特征计算类初始化
        # self.cell_feature_compute = Cell_Feature_Compute(percentage_lipid=cell_feature_compute_percentage_lipid)
        self.cell_feature_compute = Cell_Feature_Compute_Two_Channels(
            percentage_lipid=cell_feature_compute_percentage_lipid)

    def __call__(self, image_p_path, mask_path, csv_save_path):
        """
        单张图像后处理后计算细胞特征
        :param image_p_path: 输入原始蛋白图像路径
        :param mask_path: 输入图像的分割结果mask
        :param csv_save_path: 细胞分析保存的excel文件路径
        """
        mask_mark = cv2.imread(mask_path, 0)
        image_l_path = image_p_path.replace(" P 791.8nm ", " L 796.8nm ")
        if not os.path.exists(image_l_path):
            return mask_mark
        image_l = np.loadtxt(image_l_path)
        image_p = np.loadtxt(image_p_path)

        # 像素值都大于0
        if np.min(image_p) < 0:
            image_p[image_p < 0] = 0
        if np.min(image_l) < 0:
            image_l[image_l < 0] = 0

        # 去除边缘细胞
        mask_mark = self.remove_edge_or_small_cell(mask_mark)

        # 细胞特征计算
        self.cell_feature_compute(image_lipid=image_l, image_protein=image_p, label_mark=mask_mark,
                                  feature_save_path=csv_save_path)

        return mask_mark


if __name__ == "__main__":
    import tifffile
    import glob

    path = "./data/20230324_beihang_data_mark_split"
    image_pre = Image_Postprocessing_Utils()
    folder_path_list = glob.glob(path + "/*")
    for case_path in folder_path_list:
        if case_path[-4:0] == ".csv":
            continue
        case_path_list = glob.glob(case_path + "/*.mha")
        for case_folder in case_path_list:
            image_path_list = glob.glob(case_folder.rsplit(".mha", 1)[0] + "/*result.jpg")
            # 图像的前处理
            for image_path in image_path_list:
                print(image_path)
                mask_split = image_pre(mask_path=image_path, image_p_path="..", csv_save_path="..")
                mask_split = (mask_split > 0) * 255
                cv2.imwrite(image_path.replace("result.jpg", "mask_split.jpg"), mask_split)
