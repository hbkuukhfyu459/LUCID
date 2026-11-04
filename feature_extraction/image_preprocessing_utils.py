#!/usr/bin/python
# -*- coding: utf-8 -*-
import glob
import sys

sys.path.append("./image_processing")

from image_preprocessing.image_32bit_to_8bit import Image_32bit_to_8bit
from image_preprocessing.contrast_stretch import Contrast_Stretch
from image_preprocessing.txt2image import Txt2Image
from image_preprocessing.substracts_backgroud import Substracts_background
import cv2


class Image_Preprocessing_Utils(object):
    def __init__(self, debug=False,
                 contrast_stretch_flag=False, contrast_stretch_set_minmax=False, contrast_stretch_mmin=0,
                 contrast_stretch_mmax=255, contrast_stretch_saturated=0.5,
                 substracts_background_flag=False
                 ):
        """
        图像前处理参数初始化
        :param flag: 是否debug处理结果

        # 对比度拉伸参数设置
        :param contrast_stretch_flag: 是否进行对比度拉伸
        :param contrast_stretch_set_minmax: 是否采用设置最小最大阈值设置进对比度拉伸
        :param contrast_stretch_mmin: 设置最小阈值
        :param contrast_stretch_mmax: 设置最大阈值
        :param contrast_stretch_saturated: 采用饱和度拉伸方法设置的饱和度系数

        # 减去背景类设置
        :param substracts_background_flag: 是否减去背景

        """

        self.debug = debug

        # txt转图像类初始化
        self.txt2image = Txt2Image()

        # 数据转换类初始化
        self.image_32bit_to_8bit = Image_32bit_to_8bit()

        # 对比度拉伸类初始化
        self.contrast_stretch_flag = contrast_stretch_flag
        self.contrast_stretch = Contrast_Stretch(set_minmax=contrast_stretch_set_minmax, mmin=contrast_stretch_mmin,
                                                 mmax=contrast_stretch_mmax, saturated=contrast_stretch_saturated)

        # 背景去除类初始化
        self.substracts_background_flag = substracts_background_flag
        self.substracts_background = Substracts_background()

    def __call__(self, image_path):
        """
        图像前处理配制实现自动化
        :param image_path: 输入图像路径
        :return: 处理过后的图像
        """

        # txt文件图像读入
        image = self.txt2image(image_path)

        # 图像格式转换
        image = self.image_32bit_to_8bit(image)
        if self.debug:
            cv2.imwrite("./data/image.tif", image)

        # 第一次背景去除
        if self.substracts_background_flag:
            image = self.substracts_background(image, 100)
            if self.debug:
                cv2.imwrite("./data/substracts_background100.tif", image)
        # 对比度拉升
        if self.contrast_stretch_flag:
            image = self.contrast_stretch(image)
            if self.debug:
                cv2.imwrite("./data/contrast_stretch.tif", image)

        # 第二次背景去除
        if self.substracts_background_flag:
            image = self.substracts_background(image, 50)
            if self.debug:
                cv2.imwrite("./data/substracts_background50.tif", image)

        return image


if __name__ == "__main__":
    import tifffile

    path = "./data/20230406_beihang_data_mark_split"
    image_pre = Image_Preprocessing_Utils(debug=False, substracts_background_flag=False, contrast_stretch_flag=True)
    folder_path_list = glob.glob(path + "/*")
    for case_path in folder_path_list:
        if case_path[-4:0] == ".csv":
            continue
        case_path_list = glob.glob(case_path + "/*.mha")
        for case_folder in case_path_list:
            # case_folder="./data/20230406_beihang_data_mark_split/positive/BC22.mha"
            image_path_list = glob.glob(case_folder.rsplit(".mha", 1)[0] + "/* P *.txt")
            # 图像的前处理
            for image_path in image_path_list:
                # image_path.replace("\\", "/")
                print(image_path)
                p_image_path = image_path
                l_image_path = image_path.replace(" P 791.8", " L 796.8")
                p_image = image_pre(p_image_path)
                l_image = image_pre(l_image_path)
                cv2.imwrite(p_image_path.replace(".txt", ".jpg"), p_image)
                cv2.imwrite(l_image_path.replace(".txt", ".jpg"), l_image)
