import cv2
import numpy as np


class Hole_Filling(object):
    def __init__(self, kernel_size=5, debug=False):
        """
        空洞填充类初始化
        :param kernel_size: 核大小
        :param debug: 是否debug保存结果
        """
        self.kernel_size = kernel_size
        self.debug = debug

    def filling_hole(self, img, h, w, kernel):
        """
        填充空洞
        :param img: 输入图像
        :param h: 图像高
        :param w: 图像宽
        :param kernel: 核矩阵
        :return: 填充后的图像
        """

        predict = ((img > 0) * 255).astype("uint8")
        # 腐蚀
        image_erode = cv2.erode(predict, kernel)

        if self.debug:
            cv2.imwrite("./data/image_erode.jpg",image_erode)

        # 根据副本形状建一个掩膜， 注意，长和宽必须要+2，类型只能是uint8
        mask = np.zeros([h + 4, w + 4, 1], np.uint8)
        image_mask = np.zeros([h + 2, w + 2], np.uint8)
        image_mask[1:-1, 1:-1] = image_erode
        count, image_fill, out1, out2 = cv2.floodFill(image_mask, mask, (0, 0), (255), cv2.FLOODFILL_FIXED_RANGE)
        image_fill = (image_erode < 125) * (255 - image_fill[1:-1, 1:-1])

        if self.debug:
            cv2.imwrite("./data/image_fill.jpg", image_fill)

        image_out = image_fill + image_erode
        if self.debug:
            cv2.imwrite("./data/image_out.jpg", image_out)

        # 膨胀
        image_out = cv2.dilate(image_out, kernel)
        image_out = ((image_out > 0) * 1).astype("uint8")

        # debug看空洞填充结果
        if self.debug:
            cv2.imwrite("./data/hole_fill.jpg", image_out * 255)

        return image_out

    def __call__(self, img):
        """
        batch_size*h*w分割结果后处理填充空洞区域
        :param img: 输入图像
        :return: 输出结果
        """

        # 设置腐蚀核
        kernel = np.ones([self.kernel_size, self.kernel_size], dtype=np.uint8)
        if len(img.shape) == 3:
            batch_size, h, w = img.shape[0], img.shape[1], img.shape[2]
            for i in range(batch_size):
                predict = img[i]
                image_out = self.filling_hole(predict, h, w, kernel)
                img[i] = image_out
        else:
            h, w = img.shape[0], img.shape[1]
            img = self.filling_hole(img, h, w, kernel)

        return img


if __name__ == "__main__":
    from cell_split import Cell_Split
    from single_cell_extract import Single_Cell_Extract
    path = "./data/6_2_bw_predict.jpg"

    image = cv2.imread(path, 0)
    image = (image > 125) * 1
    Hole_filling = Hole_Filling(debug=True)
    image = Hole_filling(image)

