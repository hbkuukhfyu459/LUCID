import cv2
import numpy as np


class Remove_Edge_OR_Small_Cell(object):
    def __init__(self, connectivity=4, debug=False):
        """
        单个细胞提取类参数初始化
        :param connectivity: 连通域认为是一个区域
        :param debug: 是否debug保存结果
        """
        self.connectivity = connectivity
        self.debug = debug

    def __call__(self, image):
        """
        单个细胞区域提取
        :param image: 输入图像
        :return:
               count：连通区域个数
               image_out：连通区域的mask
        """
        image = np.array(image)
        image_edge = np.zeros(image.shape)
        image_mask = image_edge.copy()
        image_edge[0:2, :] = 1
        image_edge[:, 0:2] = 1
        image_edge[-2:, :] = 1
        image_edge[:, -2:] = 1
        count = np.max(image)
        index = 1
        for i in range(count):
            if np.sum(image == (i + 1)) < 300:
                continue
            if np.sum((image == (i + 1)) * image_edge) > 0:
                continue
            image_mask = image_mask + (image == (i + 1)) * index
            index = index + 1
        # count, image_out = cv2.connectedComponents(image_mask.astype("uint8"), connectivity=self.connectivity)

        if self.debug:
            cv2.imwrite("./data/Single_Cell_Extract.png", image_mask)
        image_mask = image_mask.astype("uint8")
        return image_mask


if __name__ == "__main__":
    from cell_split import Cell_Split

    mask_path = "./data/1.png"
    mask = cv2.imread(mask_path, 0)
    # 重叠细胞分离
    mask = Remove_Edge_OR_Small_Cell(debug=True)(mask)
