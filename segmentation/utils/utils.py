import torch.nn as nn
import numpy as np
import cv2
from numba import njit
from scipy.ndimage import find_objects, gaussian_filter, generate_binary_structure, label, maximum_filter1d, \
    binary_fill_holes, binary_dilation, binary_erosion
import torch


def post_prepossing(predict, target):
    predict = predict.detach().cpu().numpy()
    target = target[:, 2, :, :]
    predict_output = []
    for i in range(predict.shape[0]):
        mask_one = generate_mask(predict[i])
        predict_output.append(mask_one)
    predict_output = torch.tensor(np.array(predict_output))

    return predict_output, target


class Diceloss_One(nn.Module):
    def __init__(self, ):
        """
        一类dice损失类
        """
        super(Diceloss_One, self).__init__()
        self.sig = nn.Sigmoid()

    def forward(self, output, target):
        """
        :param output: 输入预测
        :param target: mask
        :return: 损失
        """
        smooth = 0.001
        output = self.sig(output)
        intersect = (output * target).sum()
        union = torch.sum(output) + torch.sum(target)
        Dice = (2 * intersect + smooth) / (union + smooth)
        dice_loss = 1 - Dice
        return dice_loss


class LOSS(object):
    def __init__(self, ):
        self.loss1 = nn.MSELoss(reduce="mean")
        self.loss2 = nn.BCEWithLogitsLoss(reduce="mean")
        self.loss_dice = Diceloss_One()

    def __call__(self, predict, target):
        predict = predict.cpu()
        target = target
        loss1 = self.loss1(predict[:, 0:2, :, :], target[:, 0:2, :, :] * 5) / 2.0
        loss2 = self.loss2(predict[:, -1, :, :], target[:, -1, :, :]) + self.loss_dice(predict[:, -1, :, :],
                                                                                       target[:, -1, :, :])
        return loss1 + loss2


def generate_mask(predict):
    """
    根据预测生成对应的mask
    :param predict: 预测值是三维的c*h*w
    :return:
    """
    # predict = predict.detach().cpu().numpy()
    predict = predict.transpose(1, 2, 0)
    mask = convert_mask(predict)

    # print(mask.shape)
    # plt.figure("mask")
    # plt.imshow(mask * 255, cmap='gray')
    # plt.show()

    # 填充空洞和较小的细胞
    mask = fill_holes_and_remove_small_masks_new(mask)

    # print(mask.shape)
    # plt.figure("mask")
    # plt.imshow(mask * 255, cmap='gray')
    # plt.show()

    return mask


def convert_mask(output, cell_threshold=3, boundary_threshold=0.5):
    """ create masks using cell probability and cell boundary """
    cells = (output[..., 1] - output[..., 0]) > cell_threshold
    # plt.figure("cells")
    # plt.imshow(cells * 255, cmap='gray')
    # plt.show()

    cells = ((output[..., 1] + output[..., 0]) > cell_threshold) + (
            (-output[..., 0] - output[..., 1]) > cell_threshold) + (
                    (output[..., 0] - output[..., 1]) > cell_threshold) + cells

    selem = generate_binary_structure(cells.ndim, connectivity=1)  # 生成连通域
    labels, nlabels = label(cells, selem)  # 标记连通域

    # plt.figure("cells")
    # plt.imshow(cells * 255, cmap='gray')
    # plt.show()

    if output.shape[-1] > 2:
        slices = find_objects(labels)  # 获取连通区域索引
        dists = 10000 * np.ones(labels.shape, np.float32)
        mins = np.zeros(labels.shape, np.int32)
        borders = np.logical_and(~(labels > 0), output[..., 2] > boundary_threshold)  # 获取边缘
        pad = 10
        for i, slc in enumerate(slices):
            if slc is not None:
                slc_pad = tuple([slice(max(0, sli.start - pad), min(labels.shape[j], sli.stop + pad))
                                 for j, sli in enumerate(slc)])
                msk = (labels[slc_pad] == (i + 1)).astype(np.float32)
                msk = 1 - gaussian_filter(msk, 5)
                dists[slc_pad] = np.minimum(dists[slc_pad], msk)
                mins[slc_pad][dists[slc_pad] == msk] = (i + 1)

        labels[labels == 0] = borders[labels == 0] * mins[labels == 0]

    masks = labels
    shape0 = masks.shape
    # 细胞的重新标记
    _, masks = np.unique(masks, return_inverse=True)
    masks = np.reshape(masks, shape0)
    return masks


def fill_holes_and_remove_small_masks(masks, min_size=200):
    """ fill holes in masks (2D/3D) and discard masks smaller than min_size (2D)

    fill holes in each mask using scipy.ndimage.morphology.binary_fill_holes

    (might have issues at borders between cells, todo: check and fix)

    Parameters
    ----------------

    masks: int, 2D or 3D array
        labelled masks, 0=NO masks; 1,2,...=mask labels,
        size [Ly x Lx] or [Lz x Ly x Lx]

    min_size: int (optional, default 15)
        minimum number of pixels per mask, can turn off with -1

    Returns
    ---------------

    masks: int, 2D or 3D array
        masks with holes filled and masks smaller than min_size removed,
        0=NO masks; 1,2,...=mask labels,
        size [Ly x Lx] or [Lz x Ly x Lx]

    """

    if masks.ndim > 3 or masks.ndim < 2:
        raise ValueError('masks_to_outlines takes 2D or 3D array, not %dD array' % masks.ndim)

    slices = find_objects(masks)
    j = 0
    for i, slc in enumerate(slices):
        if slc is not None:
            msk = masks[slc] == (i + 1)
            npix = msk.sum()
            if min_size > 0 and npix < min_size:
                masks[slc][msk] = 0
            elif npix > 0:
                if msk.ndim == 3:
                    for k in range(msk.shape[0]):
                        msk[k] = binary_fill_holes(msk[k])

                else:

                    msk = binary_fill_holes(msk)

                masks[slc][msk] = (j + 1)
                j += 1
    return masks


def fill_holes_and_remove_small_masks_new(masks, min_size=300):
    """ fill holes in masks (2D/3D) and discard masks smaller than min_size (2D)

    fill holes in each mask using scipy.ndimage.morphology.binary_fill_holes

    (might have issues at borders between cells, todo: check and fix)

    Parameters
    ----------------

    masks: int, 2D or 3D array
        labelled masks, 0=NO masks; 1,2,...=mask labels,
        size [Ly x Lx] or [Lz x Ly x Lx]

    min_size: int (optional, default 15)
        minimum number of pixels per mask, can turn off with -1

    Returns
    ---------------

    masks: int, 2D or 3D array
        masks with holes filled and masks smaller than min_size removed,
        0=NO masks; 1,2,...=mask labels,
        size [Ly x Lx] or [Lz x Ly x Lx]

    """

    if masks.ndim > 3 or masks.ndim < 2:
        raise ValueError('masks_to_outlines takes 2D or 3D array, not %dD array' % masks.ndim)

    masks = np.array(masks)
    slices = np.max(masks)
    if slices == 0:
        return masks
    j = 0
    masks_out = np.zeros(masks.shape, dtype=np.uint8)
    for i in range(slices):
        mask_one = (masks == (i + 1)) * 1
        if np.sum(mask_one) < min_size:
            continue

        # 获取最大连通域
        count, image_out = cv2.connectedComponents(mask_one.astype("uint8"), connectivity=4)
        max_areas = 0
        for i in range(1, count):
            if np.sum((image_out == i) * 1) > max_areas:
                max_areas = np.sum((image_out == i) * 1)
                mask_one = (image_out == i) * 1

        # mask_one = binary_dilation(mask_one)
        mask_one = binary_fill_holes(mask_one)
        # mask_one = binary_erosion

        mask_one_process = binary_dilation(mask_one, structure=np.ones((5, 5)))
        mask_one_process = binary_erosion(mask_one_process, structure=np.ones((5, 5)))
        edge_count = np.sum(mask_one_process * 1 - mask_one * mask_one_process) / np.sum(mask_one)

        mask_one = binary_dilation(mask_one)
        mask_one = binary_erosion(mask_one)

        # print(edge_count)
        if edge_count <= 0.005:

            mask_contors = np.zeros_like(mask_one, dtype=np.uint8)
            contours, hierarchy = cv2.findContours((mask_one * 255).astype(np.uint8), cv2.RETR_TREE,
                                                   cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(contours[0])
            cv2.polylines(mask_contors, [hull], True, 1, 1)
            hull_length = np.sum(mask_contors)
            mask_contors = mask_contors * 0
            cv2.polylines(mask_contors, [contours[0]], True, 1, 1)
            cv2.polylines(mask_contors, [hull], True, 0, 3)
            no_smooth_edge = np.sum(mask_contors)

            # cv2.imshow('mask_contors', mask_contors * 255)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            # print(no_smooth_edge)
            # print(hull_length)
            # print(no_smooth_edge / hull_length)
            if no_smooth_edge / hull_length<0.5:
                masks_out = (1 - mask_one) * masks_out + mask_one * (j + 1)
                j += 1
    return masks_out


def diameters(masks):
    """
    获取细胞直径的中位数
    :param masks:
    :return:
    """
    _, counts = np.unique(np.int32(masks), return_counts=True)  # 获取细胞的大小
    counts = counts[1:]
    md = np.median(counts ** 0.5)
    if np.isnan(md):
        md = 0
    md /= (np.pi ** 0.5) / 2
    return md, counts ** 0.5


def single_cell_extract(mask, debug=False):
    """
    提取单个cell并标记为，1,2,3...
    """
    image = (mask > 0) * 1
    count, image_out = cv2.connectedComponents(image.astype("uint8"), connectivity=4)
    if debug:
        cv2.imwrite("./data/Single_Cell_Extract.jpg", image_out * 10)

    return image_out


def masks_to_flows_cpu(masks):
    """ convert masks to flows using diffusion from center pixel
    Center of masks where diffusion starts is defined to be the
    closest pixel to the median of all pixels that is inside the
    mask. Result of diffusion is converted into flows by computing
    the gradients of the diffusion density map.
    Parameters
    -------------
    masks: int, 2D array
        labelled masks 0=NO masks; 1,2,...=mask labels
    Returns
    -------------
    mu: float, 3D array
        flows in Y = mu[-2], flows in X = mu[-1].
        if masks are 3D, flows in Z = mu[0].
    mu_c: float, 2D array
        for each pixel, the distance to the center of the mask
        in which it resides
    """

    Ly, Lx = masks.shape
    yx_grad = np.zeros((2, Ly, Lx), np.float64)
    center_distance = np.zeros((Ly, Lx), np.float64)
    slices = find_objects(masks)  # 获取每个目标区域
    dia = diameters(masks)[0]
    s2 = (.15 * dia) ** 2
    for i, si in enumerate(slices):
        if si is not None:
            sr, sc = si
            ly, lx = sr.stop - sr.start + 1, sc.stop - sc.start + 1
            y, x = np.nonzero(masks[sr, sc] == (i + 1))
            y = y.astype(np.int32) + 1
            x = x.astype(np.int32) + 1
            ymed = np.median(y)
            xmed = np.median(x)
            imin = np.argmin((x - xmed) ** 2 + (y - ymed) ** 2)
            xmed = x[imin]
            ymed = y[imin]

            d2 = (x - xmed) ** 2 + (y - ymed) ** 2
            center_distance[sr.start + y - 1, sc.start + x - 1] = np.exp(-d2 / s2)

            niter = 2 * np.int32(np.ptp(x) + np.ptp(y))
            T = np.zeros((ly + 2) * (lx + 2), np.float64)
            T = _extend_centers(T, y, x, ymed, xmed, np.int32(lx), np.int32(niter))
            T[(y + 1) * lx + x + 1] = np.log(1. + T[(y + 1) * lx + x + 1])

            dy = T[(y + 1) * lx + x] - T[(y - 1) * lx + x]
            dx = T[y * lx + x + 1] - T[y * lx + x - 1]
            yx_grad[:, sr.start + y - 1, sc.start + x - 1] = np.stack((dy, dx))

    yx_grad /= (1e-20 + (yx_grad ** 2).sum(axis=0) ** 0.5)

    return yx_grad, center_distance


@njit('(float64[:], int32[:], int32[:], int32, int32, int32, int32)', nogil=True)
def _extend_centers(T, y, x, ymed, xmed, Lx, niter):
    """ run diffusion from center of mask (ymed, xmed) on mask pixels (y, x)
    Parameters
    --------------
    T: float64, array
        _ x Lx array that diffusion is run in
    y: int32, array
        pixels in y inside mask
    x: int32, array
        pixels in x inside mask
    ymed: int32
        center of mask in y
    xmed: int32
        center of mask in x
    Lx: int32
        size of x-dimension of masks
    niter: int32
        number of iterations to run diffusion
    Returns
    ---------------
    T: float64, array
        amount of diffused particles at each pixel
    """

    for t in range(niter):
        T[ymed * Lx + xmed] += 1
        T[y * Lx + x] = 1 / 9. * (T[y * Lx + x] + T[(y - 1) * Lx + x] + T[(y + 1) * Lx + x] +
                                  T[y * Lx + x - 1] + T[y * Lx + x + 1] +
                                  T[(y - 1) * Lx + x - 1] + T[(y - 1) * Lx + x + 1] +
                                  T[(y + 1) * Lx + x - 1] + T[(y + 1) * Lx + x + 1])
    return T


def masks_to_flows_gpu(masks, device=None):
    """ convert masks to flows using diffusion from center pixel
    Center of masks where diffusion starts is defined using COM
    Parameters
    -------------
    masks: int, 2D or 3D array
        labelled masks 0=NO masks; 1,2,...=mask labels
    Returns
    -------------
    mu: float, 3D or 4D array
        flows in Y = mu[-2], flows in X = mu[-1].
        if masks are 3D, flows in Z = mu[0].
    mu_c: float, 2D or 3D array
        for each pixel, the distance to the center of the mask
        in which it resides
    """
    if device is None:
        device = torch.device('cuda')

    Ly0, Lx0 = masks.shape
    Ly, Lx = Ly0 + 2, Lx0 + 2

    masks_padded = np.zeros((Ly, Lx), np.int64)
    masks_padded[1:-1, 1:-1] = masks

    # get mask pixel neighbors
    y, x = np.nonzero(masks_padded)
    neighborsY = np.stack((y, y - 1, y + 1,
                           y, y, y - 1,
                           y - 1, y + 1, y + 1), axis=0)
    neighborsX = np.stack((x, x, x,
                           x - 1, x + 1, x - 1,
                           x + 1, x - 1, x + 1), axis=0)
    neighbors = np.stack((neighborsY, neighborsX), axis=-1)

    # get mask centers
    slices = find_objects(masks)

    centers = np.zeros((masks.max(), 2), 'int')
    for i, si in enumerate(slices):
        if si is not None:
            sr, sc = si
            ly, lx = sr.stop - sr.start + 1, sc.stop - sc.start + 1
            yi, xi = np.nonzero(masks[sr, sc] == (i + 1))
            yi = yi.astype(np.int32) + 1  # add padding
            xi = xi.astype(np.int32) + 1  # add padding
            ymed = np.median(yi)
            xmed = np.median(xi)
            imin = np.argmin((xi - xmed) ** 2 + (yi - ymed) ** 2)
            xmed = xi[imin]
            ymed = yi[imin]
            centers[i, 0] = ymed + sr.start
            centers[i, 1] = xmed + sc.start

    # get neighbor validator (not all neighbors are in same mask)
    neighbor_masks = masks_padded[neighbors[:, :, 0], neighbors[:, :, 1]]
    isneighbor = neighbor_masks == neighbor_masks[0]
    ext = np.array([[sr.stop - sr.start + 1, sc.stop - sc.start + 1] for sr, sc in slices])
    n_iter = 2 * (ext.sum(axis=1)).max()
    # run diffusion
    mu = _extend_centers_gpu(neighbors, centers, isneighbor, Ly, Lx,
                             n_iter=n_iter, device=device)

    # normalize
    mu /= (1e-20 + (mu ** 2).sum(axis=0) ** 0.5)

    # put into original image
    mu0 = np.zeros((2, Ly0, Lx0))
    mu0[:, y - 1, x - 1] = mu
    mu_c = np.zeros_like(mu0)
    return mu0, mu_c


def _extend_centers_gpu(neighbors, centers, isneighbor, Ly, Lx, n_iter=200, device=torch.device('cuda')):
    """ runs diffusion on GPU to generate flows for training images or quality control

    neighbors is 9 x pixels in masks,
    centers are mask centers,
    isneighbor is valid neighbor boolean 9 x pixels

    """
    if device is not None:
        device = device
    nimg = neighbors.shape[0] // 9
    pt = torch.from_numpy(neighbors).to(device)

    T = torch.zeros((nimg, Ly, Lx), dtype=torch.double, device=device)
    meds = torch.from_numpy(centers.astype(int)).to(device).long()
    isneigh = torch.from_numpy(isneighbor).to(device)
    for i in range(n_iter):
        T[:, meds[:, 0], meds[:, 1]] += 1
        Tneigh = T[:, pt[:, :, 0], pt[:, :, 1]]
        Tneigh *= isneigh
        T[:, pt[0, :, 0], pt[0, :, 1]] = Tneigh.mean(axis=1)
    del meds, isneigh, Tneigh
    T = torch.log(1. + T)
    # gradient positions
    grads = T[:, pt[[2, 1, 4, 3], :, 0], pt[[2, 1, 4, 3], :, 1]]
    del pt
    dy = grads[:, 0] - grads[:, 1]
    dx = grads[:, 2] - grads[:, 3]
    del grads
    mu_torch = np.stack((dy.cpu().squeeze(0), dx.cpu().squeeze(0)), axis=-2)
    return mu_torch


if __name__ == "__main__":
    import time

    path = "./data/test.jpg"
    image = cv2.imread(path, 0)
    mask_one = (image > 125) * 1
    mask_mark = single_cell_extract(mask_one, debug=True)
    start = time.time()
    yx_grad, center_distance = masks_to_flows_cpu(mask_mark)
    print(time.time() - start)
    print(np.max(yx_grad))
    print(np.min(yx_grad))
    cv2.imwrite("./data/y.jpg", yx_grad[0] * 255)
    cv2.imwrite("./data/x.jpg", yx_grad[1] * 255)

    target = np.concatenate((yx_grad * 5, mask_one[None, :, :]))
    generate_mask(target)
