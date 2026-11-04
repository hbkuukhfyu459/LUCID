import numpy as np
import cv2


class Image_32bit_to_8bit(object):
    def __init__(self, debug=False):
        """
        初始化图像格式类参数
        :param debug: 是debug保存结果
        """
        self.debug = debug

    def __call__(self, image):
        """
        32bit转换8bit
        :param image: 输入图像
        :return: 图片转换结果
        """
        low, high = np.amin(image), np.amax(image)
        image = 255 * (image - low) / (high - low)
        image = image.astype('uint8')
        if self.debug:
            cv2.imwrite("./data/1.jpg", image)
        return image


if __name__ == "__main__":
    from PIL import Image
    from gaussian_filter import Gaussian_Filter
    from bandpass_filter import Bandpass_Filter
    from gamma_transform import Gamma_Transform
    from background_remove_and_auto_contrast import Background_Remove_and_Auto_Contrast

    path = "./data/Step size0Dwell time50 exfoliated cell 11-16 YU 790nm 1030nm stepsize0.005 400pixels PMT8-80 001.tif"
    image = Image.open(path)
    Image_format = Image_32bit_to_8bit(True)
    image = Image_format(image)
    Image_guass = Gaussian_Filter(debug=True)
    image = Image_guass(image)

    Image_bandpass = Bandpass_Filter(debug=True)
    image = Image_bandpass(image)

    Image_gamma = Gamma_Transform(1.4,debug=True)
    image = Image_gamma(image)

    Image_Background_Remove_and_Auto_Contrast = Background_Remove_and_Auto_Contrast(debug=True)
    image = Image_Background_Remove_and_Auto_Contrast(image)
