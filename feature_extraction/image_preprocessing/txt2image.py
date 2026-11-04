import numpy as np


class Txt2Image(object):
    def __init__(self, debug=False):
        self.debug = debug

    def __call__(self, path):
        image = np.loadtxt(path)
        if self.debug:
            import cv2
            from image_32bit_to_8bit import Image_32bit_to_8bit
            image=Image_32bit_to_8bit()(image)
            cv2.imwrite("./data/1.tif", image)
        return image
if __name__ =="__main__":
    path = "./data/Step size0Dwell time10 1 L 796.8nm 80mW 1031nm 300mW 800 0.0025 1000fs X Phase 125.txt"
    txt2image=Txt2Image(debug=True)
    image=txt2image(path)
    import cv2
    from substracts_backgroud import Substracts_background
    image = Substracts_background()(image,100)
    cv2.imwrite("./data/2.tif", image)
    from contrast_stretch import Contrast_Stretch
    contrast_star=Contrast_Stretch(set_minmax=False,saturated=0.35)
    image = contrast_star(image)
    cv2.imwrite("./data/3.tif", image)
    image = Substracts_background()(image,50)
    cv2.imwrite("./data/4.tif", image)



