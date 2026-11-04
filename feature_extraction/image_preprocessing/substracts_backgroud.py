from skimage import restoration
from cv2_rolling_ball import subtract_background_rolling_ball

class Substracts_background(object):

    def __init__(self, debug=False):
        self.debug = debug

    def __call__(self, img, radius):
        """
        Calculates and subtracts or creates background from image.

        Parameters
        ----------
        img : uint8 np array
            Image
        radius : int
            Radius of the rolling ball creating the background (actually a
                          paraboloid of rotation with the same curvature)
        Returns
        -------
        img: uint8 np array
        Background subtracted image

        """
        img, background = subtract_background_rolling_ball(img, radius, light_background=False,
                                                           use_paraboloid=False, do_presmooth=False)
        return img
