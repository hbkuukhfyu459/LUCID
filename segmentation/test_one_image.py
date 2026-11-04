import tifffile
import torch
import glob
from PIL import Image
from torchvision import transforms
import numpy as np
import cv2
from utils.utils import generate_mask
import colorsys
import random


class Test_One_Image(object):
    def __init__(self, model_name, model_path, cuda_flag=False, new_size=(400, 400)):
        """
        测试一个文件夹中的图像
        :param model_name: 模型名称
        :param new_size: 模型训练的图像大小 例：(400,400)
        :param model_path: 模型保存的路径
        :param cuda_flag: 是否使用cuda
        :param hole_filling_flag: 是否使用就处理空洞填充
        """
        model_path = model_path + "/" + model_name + "_checkpoint_final.pt"
        self.cuda_flag = cuda_flag
        self.model = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
        self.new_size = new_size
        self.to_tensor = transforms.ToTensor()
        self.model_name = model_name

    def random_colors(self, class_num, bright=True):
        """
        生成随机颜色。为了获得视觉上明显的颜色，在HSV空间中生成它们，然后转换为RGB。
        :param class_num: 颜色的种类
        :param bright: 是否是明亮的颜色
        :return: 输出颜色列表
        """
        brightness = 1.0 if bright else 0.7
        hsv = [(i / class_num, 1, brightness) for i in range(class_num)]
        colors = list(map(lambda c: colorsys.hsv_to_rgb(*c), hsv))
        random.shuffle(colors)
        return colors

    def apply_mask(self, image, mask, color, alpha=0.5):
        """
        将mask填充到图像上
        :param image: 输入图像
        :param mask: 掩膜
        :param color: 颜色列表
        :param alpha: 比例系数
        :return: 输出mask填充到图像中结果
        """
        for c in range(3):
            image[:, :, c] = np.where(mask == 1,
                                      image[:, :, c] * (1 - alpha) +
                                      255 * alpha * color[c],
                                      image[:, :, c])
        return image

    def __call__(self, folder_path):
        """
        测试一个文件夹图像
        :param folder_path:文件夹路径
        """

        image_list = glob.glob(folder_path + "/* P 791.8nm *image.jpg")
        # image_list = glob.glob(folder_path + "/*.jpg")
        colors = self.random_colors(300)

        for i in range(len(image_list)):
            print("处理第" + str(i + 1) + "张图片！")
            image_name = image_list[i].rsplit("image.jpg", 1)[0]
            img = Image.open(image_list[i]).convert("L")
            img = self.to_tensor(img)
            h, w = img.shape[1], img.shape[2]
            img = transforms.Resize(self.new_size, Image.NEAREST)(img).unsqueeze(0)
            if self.cuda_flag:
                img = img.cuda()
                self.model.cuda()
            if "deep" in self.model_name:
                predict = self.model(img)[-1]
            else:
                predict = self.model(img)
            predict = predict.detach().cpu().numpy()
            predict_output = generate_mask(predict[0])
            predict_output = np.array(predict_output)
            result = cv2.resize(predict_output.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)

            img = cv2.cvtColor(np.array(img.cpu())[0,0,:,:], cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)

            for w in range(1, np.max(result) + 1):
                img = self.apply_mask(img, (result == w) * 1, colors[w])
            cv2.imwrite(image_name + "result_overlay.png", img)
            cv2.imwrite(image_name + "result.png", result)
            # cv2.imwrite(image_name + "result_show.png", result * 255)


if __name__ == "__main__":
    from image_processing.image_preprocessing.contrast_stretch import Contrast_Stretch

    image_pre = Contrast_Stretch(set_minmax=False, mmin=0, mmax=255, saturated=0.5)
    path = "./data/test"
    image_list = glob.glob(path + "/*.tif")
    for i in range(len(image_list)):
        print(i)
        image = tifffile.imread(image_list[i])
        # image = image_pre(image)
        image = np.array(image)
        image = (image - np.min(image)) / (np.max(image) - np.min(image)) * 255
        cv2.imwrite(image_list[i].rsplit(".tif", 1)[0] + "1.jpg", image[:100, :100])
        cv2.imwrite(image_list[i].rsplit(".tif", 1)[0] + "2.jpg", image[100:200, :100])
        cv2.imwrite(image_list[i].rsplit(".tif", 1)[0] + "3.jpg", image[:100, 100:200])
        cv2.imwrite(image_list[i].rsplit(".tif", 1)[0] + "4.jpg", image[100:200, 100:200])
        cv2.imwrite(image_list[i].rsplit(".tif", 1)[0] + ".jpg", image)

    test = Test_One_Image("cell_pose_deep_multiscale_v2", new_size=(400, 400), cuda_flag=True,
                          model_path="./checkpoint")
    test(path)
