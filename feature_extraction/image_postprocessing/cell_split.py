from skimage import segmentation
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
import cv2


class Cell_Split(object):
    def __init__(self, min_distance=12, kernel=11, debug=False):
        """
        细胞分离类初始化参数
        :param min_distance: 寻找极大值中最高点之间差的距离之内就去除
        :param kernel: 局部极大值点的核大小
        :param debug: 是否debug保存细胞分离结果
        """
        self.min_distance = min_distance
        self.kernel = kernel
        self.debug = debug

    def __call__(self, image):
        """
        对重叠细胞进行分离
        :param image: 输入图像
        :return: 细胞分离后的图像
        """

        image = (image > 0) * 255

        # 计算距离图
        distance = ndi.distance_transform_edt(image)

        # 获取局部极大值点
        max_coords = peak_local_max(distance, labels=image, exclude_border=0, min_distance=self.min_distance,
                                    footprint=np.ones((self.kernel, self.kernel)))

        # 生成种子点
        local_maxima = np.zeros_like(image, dtype=bool)
        local_maxima[tuple(max_coords.T)] = True
        markers = ndi.label(local_maxima)[0]

        # 分水岭算法的分割结果
        labels = segmentation.watershed(-distance, markers, mask=image, watershed_line=True)
        # image[labels == 0] = 0

        if self.debug:
            cv2.imwrite("./data/cell_split.jpg", labels*2)
        return labels
if __name__ == "__main__":

    mask_path = "./data/test.png"
    mask = cv2.imread(mask_path, 0)
    mask = (mask > 125) * 1

    cell_split=Cell_Split(debug=True)
    # 重叠细胞分离
    mask = cell_split(mask)
