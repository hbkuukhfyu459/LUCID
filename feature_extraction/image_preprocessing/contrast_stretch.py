import numpy as np
import cv2


class Contrast_Stretch(object):
    def __init__(self, set_minmax=False, mmin=0, mmax=255, saturated=0.7, debug=False):
        """
        对比度拉伸类参数初始化，
        实现功能：
                1、基于饱和度设置的对比度拉伸
                2、基于设置的阈值对比度拉伸
        :param set_minmax:

        :param mmin: 设置阈值的最小是
        :param mmax: 设置阈值的最大值
        :param saturated: 基于饱和度对比度拉伸的饱和值
        :param debug: 是否debug保存结果
        """
        self.set_minmax = set_minmax
        self.mmin = mmin
        self.mmax = mmax
        self.saturated = saturated
        self.debug = debug

    def __call__(self, image):
        """
        对比度拉伸,针对8bit灰度图像
        :param image:
        :return:
        """
        if self.set_minmax:
            mmin = self.mmin
            mmax = self.mmax
        else:
            image_max = np.max(image)
            image_min = np.min(image)

            # 计算像素数量的阈值
            threshold = image.shape[0] * image.shape[1] * self.saturated / 200.0

            # 获取自动阈值的最小阈值
            i = image_min
            found = True
            count = 0
            while (found and (i < image_max)):
                i = i + 1
                count = count + np.sum((image == i) * 1)
                if count > threshold:
                    found = False
            mmin = i

            # 获取自动阈值的最大阈值
            i = image_max
            found = True
            count = 0
            while (found and (i > image_min)):
                i = i - 1
                count = count + np.sum((image == i) * 1)
                if count > threshold:
                    found = False
            mmax = i

        # 对比度拉升
        MIN, MAX = 0, 255
        image = (image < mmin) * mmin + (image > mmax) * mmax + (1 - (image < mmin) - (image > mmax)) * image
        image = (image - mmin) / (mmax - mmin) * (MAX - MIN) + MIN
        image = image.astype("uint8")

        if self.debug:
            cv2.imwrite("./data/3.jpg", image)
        return image
