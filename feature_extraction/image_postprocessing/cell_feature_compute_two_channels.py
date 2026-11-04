import matplotlib.pyplot as plt
import cv2
import math
import numpy as np
import pandas as pd
from skimage import morphology, measure


class Cell_Feature_Compute_Two_Channels(object):
    def __init__(self, percentage_lipid=0.2, debug=False):
        """
        two channels image cell feature compute
        :param percentage_lipid: the percentage of lipid
        :param debug: save result image or not
        """
        self.percentage_lipid = percentage_lipid
        self.coefficient_matrix = np.matrix([[1.28583, -0.32401], [-0.13406, 1.28583]])
        self.debug = debug

    def preprocess_protein(self, image_protein, threshold_p):
        """
        protein image preprocessing
        :param image_protein: protein image
        :return: protein mask
        """
        # threshold segment
        ret, mask = cv2.threshold(image_protein, threshold_p, 1, cv2.THRESH_BINARY)

        # remove small object
        mask = morphology.remove_small_objects(np.array(mask, bool), 1)

        # filling hole
        mask = morphology.remove_small_holes(np.array(mask, bool), 10)

        # format conversion
        mask = np.uint8(mask)

        # open compute
        kernel_open = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

        return mask

    def preprocess_lipid(self, image_lipid, threshold_l):
        """
        lipid image preprocessing
        :param image_lipid: lipid image
        :return: lipid mask
        """

        # threshold segment
        ret, mask = cv2.threshold(image_lipid, threshold_l, 1, cv2.THRESH_BINARY)

        # close compute
        kernel_close = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_close, iterations=1)

        return mask

    def two_colour_image(self, image_lipid, image_protein, label_mark):
        """
        merge RGB image
        :param image_lipid: lipid image
        :param image_protein: protein image
        :param label_mark: cell mark label
        :return:
                 image_P: remove background protein image
                 image_L: remove background lipid image
                 merged: merge RGB image
        """

        # Invert the coefficient matrix
        invert_matrix = self.coefficient_matrix.I

        # compute two colours image
        mask = (label_mark > 0) * 1
        image_P = invert_matrix[1, 0] * image_lipid + invert_matrix[1, 1] * image_protein
        image_L = invert_matrix[0, 0] * image_lipid + invert_matrix[0, 1] * image_protein

        # filter background
        image_P = np.multiply(image_P, mask)
        image_L = np.multiply(image_L, mask)

        # zero negative number
        image_P[image_P < 0] = 0
        image_L[image_L < 0] = 0

        # normalization
        image_P = image_P / np.max(image_P)
        image_L = image_L / max(np.max(image_P), np.max(image_L))

        # merge RGB image
        merged = cv2.merge([image_P, image_L, np.zeros(image_P.shape)])

        return image_P, image_L, merged

    def lipid_threshold(self, single_cell_image):
        """
        achieve lipid threshold
        :param single_cell_image: have one cell image
        :return: the lipid threshold
        """

        # sort from big to small
        sortedlist = sorted(single_cell_image.flatten(), reverse=True)

        # 计算细胞面积，乘以最初设定的百分比
        cell_area = np.where(single_cell_image > 0)[0].shape[0]
        lipid_thresh = sortedlist[int(cell_area * self.percentage_lipid)]

        return lipid_thresh

    def morphology_feature(self, label_mark):
        """
        morphology feature compute
        :param label_mark: label mark
        :return: feature data in DataFrame format
        """

        # area：区域的像素数
        # centroid：重心坐标
        # eccentricity：离心率，焦距与主轴长度的比值，值域[0,1)，0为正圆
        # equivalent_diameter：相同面积下的正圆的直径
        # major_axis_length：长轴长
        # minor_axis_length：短轴长
        # orientation：椭圆主轴与x轴的夹角
        # perimeter：周长

        Properties = measure.regionprops_table(label_mark, properties=('area', 'centroid', 'eccentricity',
                                                                       'equivalent_diameter', 'major_axis_length',
                                                                       'minor_axis_length', 'orientation',
                                                                       'perimeter',
                                                                       'solidity'))

        # 形状(shape)：4*pi*面积/周长^2
        Properties['shape'] = np.array(4 * np.pi * Properties['area']
                                       / Properties['perimeter'] ** 2)

        # 细胞的圆度 (roundness)
        Properties['roundness'] = 4 * Properties['area'] / (np.pi * Properties['major_axis_length'] ** 2)

        features_data = pd.DataFrame(Properties)

        return features_data

    def nuclear_feature(self, image_mask_lipid, image_mask_protein, label_mark, debug_save_path):
        """
        nuclear feature compute
        :param image_mask_lipid: lipid image
        :param label_mark: cell mark label
        :return: feature data in DataFrame format
        """

        # core_area: 细胞核面积
        # cytoplasm_area: 细胞质面积
        # nm_ratio: 核质比

        features_data = pd.DataFrame(columns=['core_area', 'cytoplasm_area', 'nm_ratio', 'cytoplasm_area_fraction',
                                              'lipid_intensity_in_cytoplasm', 'protein_intensity_in_cytoplasm'])
        cell_num = np.max(label_mark)
        cytoplasm_image = np.zeros_like(label_mark, dtype='int32')
        core_image = np.zeros_like(label_mark, dtype='int32')
        kernel = np.ones((3, 3), np.uint8)
        for i in range(cell_num):
            # 选出第i号细胞，令细胞核为1、细胞质大于1
            cell_mask = (label_mark == (i + 1)) * 255
            cell_mask = cv2.erode(cell_mask.astype('uint8'), kernel, iterations=2)
            cell_i = (image_mask_lipid + 1) * (cell_mask == 255)
            cytoplasm_area = np.where(cell_i > 1.1)[0].shape[0]
            cytoplasm_mask = (cell_i > 1.1) * 1
            cytoplasm_image += cytoplasm_mask
            core_mask = (cell_i >= 1) * (cell_i < 1.1) * 1
            core_image += core_mask
            core_area = np.sum(core_mask)
            # print(core_area)

            # cell_i = ((cell_i - np.min(cell_i)) / (np.max(cell_i) - np.min(cell_i)))*255
            # threshold, binary_mask = cv2.threshold(cell_i.astype('uint8'), 0, 255,
            #                                        cv2.THRESH_MASK + cv2.THRESH_OTSU)
            # print(threshold)
            # cytoplasm_area = np.where(cell_i >= threshold)[0].shape[0]
            # cytoplasm_mask = (cell_i >= threshold) * 1
            # core_area = np.where(cell_i < threshold)[0].shape[0]
            # cytoplasm_image += cytoplasm_mask
            # core_image += (cell_i < threshold) * 1

            lipid_intensity_in_cytoplasm = np.sum(cytoplasm_mask * image_mask_lipid) / (np.sum(cytoplasm_mask) + 1e-5)
            protein_intensity_in_cytoplasm = np.sum(cytoplasm_mask * image_mask_protein) / (
                    np.sum(cytoplasm_mask) + 1e-5)

            # 若计算出的细胞质太小，明显不合理，则滤掉
            if cytoplasm_area <= 10:
                ratio = 0
            else:
                ratio = core_area / (cytoplasm_area + 1e-5)  # 核质比

            # 计算细胞质的占比
            cytoplasm_area_fraction = cytoplasm_area / np.sum((cell_mask == 255) * 1)

            features_data.loc[i] = [core_area, cytoplasm_area, ratio, cytoplasm_area_fraction,
                                    lipid_intensity_in_cytoplasm, protein_intensity_in_cytoplasm]
        if self.debug:
            cv2.imwrite(debug_save_path.replace(".csv", "cytoplasm_image.jpg"), cv2.merge([
                (1 - (label_mark > 0) * cytoplasm_image) * image_mask_lipid * 255,
                (1 - (label_mark > 0) * cytoplasm_image) * image_mask_lipid * 255,
                ((1 - (label_mark > 0) * cytoplasm_image) * image_mask_lipid + (
                        label_mark > 0) * cytoplasm_image) * 255]))
            cv2.imwrite(debug_save_path.replace(".csv", "core_image.jpg"), cv2.merge([
                (1 - (label_mark > 0) * core_image) * image_mask_lipid * 255,
                (1 - (label_mark > 0) * core_image) * image_mask_lipid * 255,
                ((1 - (label_mark > 0) * core_image) * image_mask_lipid + (label_mark > 0) * core_image) * 255]))

        return features_data

    def lipid_feature(self, image_mask_lipid, label_mark, morphology_feature, core_features):
        """
        achieve lipid feature
        :param image_mask_lipid: lipid image
        :param label_mark: label mark
        :param morphology_feature: cell morphology feature (DataFrame type)
        :return: lipid feature in DataFrame format
        """

        # ldrop_num: 脂滴的数量
        # ldrop_area: 脂滴的面积
        # LD_ratio: 脂滴在细胞中的占比
        # ldrop_to_center: 脂滴到中心的距离
        # relative_d: 脂滴到细胞重心的相对平均距离

        # 创建用于储存的DataFrame
        ldrop_feature = pd.DataFrame(columns=['Ldrop_num', 'Ldrop_area', 'LD_ratio',
                                              'LD_to_cen', 'relative_d', 'lipid_intensity_in_LDarea',])
        # 创建用于储存脂滴图像信息的空图
        lipid_mask = np.zeros(image_mask_lipid.shape)
        cell_num = np.max(label_mark)
        # 一次循环分析图中的一个细胞
        for i in range(cell_num):
            # 选出第i号细胞所在区域
            cell_i = image_mask_lipid * (label_mark == (i + 1))

            # 确定脂滴的阈值
            Thresh_ldrop = self.lipid_threshold(cell_i) + 0.2

            if Thresh_ldrop > cell_i.max():
                # 如果第20%的亮度加上一个较小的常数便轻松超过了细胞最亮值
                # 说明这个细胞亮度比较均匀，大概率是正常细胞，没必要统计脂滴信息
                ldrop_feature.loc[i] = [0, 0, 0, 0, 0, 0]
            else:
                # 阈值分割
                ret, single_lipid_mask = cv2.threshold(cell_i, Thresh_ldrop, 1, cv2.THRESH_BINARY)

                # 统计脂滴数量，并标记序列
                label_ldrop, ldrop_num = measure.label(single_lipid_mask,
                                                       return_num=True, connectivity=2)

                # 计算脂滴区域的脂质强度
                lipid_intensity_in_LDarea = np.sum(single_lipid_mask * image_mask_lipid) / np.sum(single_lipid_mask)

                # 统计脂滴面积、位置
                ldrop_props = pd.DataFrame(measure.regionprops_table(
                    label_ldrop, properties=('area', 'centroid')))
                # 计算脂滴面积之和
                ldrop_area = ldrop_props['area'].sum()

                # 计算脂滴占比
                cell_area = morphology_feature['area'][i]
                LD_ratio = round(ldrop_area / cell_area, 3)

                # 计算脂滴到细胞重心的绝对平均距离

                # 细胞重心坐标
                [center_x, center_y] = [morphology_feature['centroid-0'][i],
                                        morphology_feature['centroid-1'][i]]

                # 初始化距离
                ldrop_center = 0

                # 循环次数是脂滴的数量
                for j in range(ldrop_num):
                    # 脂滴坐标
                    [ldrop_x, ldrop_y] = [ldrop_props['centroid-0'][j],
                                          ldrop_props['centroid-1'][j]]
                    distance = math.sqrt((center_x - ldrop_x) ** 2 + (center_y - ldrop_y) ** 2)
                    ldrop_center = ldrop_center + distance
                # 求平均值并保留三位小数
                ldrop_center = round(ldrop_center / (ldrop_num + 1e-5), 3)

                # 计算脂滴到细胞重心的相对平均距离（与细胞半径做比值）,保留三位小数
                relative_1 = round(ldrop_center /
                                   morphology_feature['equivalent_diameter'][i], 3)

                ldrop_feature.loc[i] = [ldrop_num, ldrop_area, LD_ratio,
                                        ldrop_center, relative_1, lipid_intensity_in_LDarea]

                # 将每一个细胞的脂滴叠在一张图里
                lipid_mask = lipid_mask + single_lipid_mask

        return ldrop_feature, lipid_mask

    def ratio_of_protein_lipid(self, label_mark, image_mask_protein, image_mask_lipid):
        """
        achieve the ratio of protein and lipid
        :param label_mark: cell label mark
        :param image_mask_protein: protein image (remove background)
        :param image_mask_lipid: lipid image (remove background)
        :return: the ratio of protein and lipid in DataFrame format
        """

        # 创建用于储存的DataFrame
        ratio_of_PL = pd.DataFrame(columns=['Ratio_PL_1', 'Ratio_LP_1',
                                            'Ratio_PL_2', 'Ratio_LP_2', 'lipid_intensity', 'protein_intensity'])

        cell_num = np.max(label_mark)

        # 每一次循环计算一个细胞的蛋白质-脂质比
        for i in range(cell_num):
            # 选中第i号细胞
            cell_i_L = image_mask_lipid * (label_mark == (i + 1))
            cell_i_P = image_mask_protein * (label_mark == (i + 1))
            lipid_intensity = np.sum(image_mask_lipid * (label_mark == (i + 1))) / np.sum((label_mark == (i + 1)) * 1)
            protein_intensity = np.sum(image_mask_protein * (label_mark == (i + 1))) / np.sum(
                (label_mark == (i + 1)) * 1)

            # 蛋白质-脂质比的计算思路有二：
            # 其一是面积比，若某pixel的蛋白质信号强则视为蛋白质，反之为脂质，
            # 再用蛋白质的面积除以脂质的面积。
            # 但在成像中发现，蛋白质信号整体偏强，某些pixel的蛋白质信号仅略强于脂质信号，
            # 若强行站队，将导致部分脂质信号未被统计，比值可能偏高。
            # 其二是灰度比，用蛋白质的灰度之和除以脂质灰度之和，
            # 这样能够充分利用每个pixel的蛋白质脂质信号。

            # 思路一
            # 先创建一个空图
            map_1 = np.zeros(label_mark.shape)
            # 若脂质信号>蛋白质信号，认为该点是脂质，标记为1
            map_1[(cell_i_L - cell_i_P) > 0] = 1
            # 若蛋白质信号>脂质信号，认为该点是蛋白质，标记为2
            map_1[(cell_i_P - cell_i_L) > 0] = 2
            # 统计两个标签的数量
            num_L = (map_1 == 1).sum()
            num_P = (map_1 == 2).sum()
            # 计算蛋白质脂质比、脂质蛋白质比，保留三位小数
            if num_L <= 20:
                ratio_PL_1 = 0
            else:
                ratio_PL_1 = round(num_P / num_L, 3)
            if num_P <= 20:
                ratio_LP_1 = 0
            else:
                ratio_LP_1 = round(num_L / num_P, 3)

            # 思路二
            # 统计灰度之和
            num_gray_L = (cell_i_L).sum()
            num_gray_P = (cell_i_P).sum()
            # 计算蛋白质脂质比、脂质蛋白质比，保留三位小数
            if num_gray_L <= 20:
                ratio_PL_2 = 0
            else:
                ratio_PL_2 = round(num_gray_P / num_gray_L, 3)
            if num_gray_P <= 20:
                ratio_LP_2 = 0
            else:
                ratio_LP_2 = round(num_gray_L / num_gray_P, 3)

            # 储存于DataFrame中
            ratio_of_PL.loc[i] = [ratio_PL_1, ratio_LP_1, ratio_PL_2, ratio_LP_2, lipid_intensity, protein_intensity]

        return ratio_of_PL

    def imaging_feature(self, label_mark, lipid_image, protein_image, core_features):
        """
        achieve the imaging feature
        :param label_mark: cell label mark
        :param lipid_image: original lipid image
        :param protein_image: original protein image
        :return: imaging feature in DataFrame format
        """

        imaging_feature = pd.DataFrame(
            columns=['Cyto_Imaging_L', 'Cyto_Imaging_P', 'Imaging_L', 'Imaging_P', 'Imaging_Ldrop'])
        lipid_mask = np.zeros_like(label_mark)
        cell_num = np.max(label_mark)
        # 每一次循环计算一个细胞的成像特征
        for i in range(cell_num):
            # 选中第i号细胞
            cell_i_L = lipid_image * (label_mark == (i + 1))
            cell_i_P = protein_image * (label_mark == (i + 1))
            cell_i_cyto_L = lipid_image * (label_mark == (i + 1)) * (lipid_image > 0.05)
            cell_i_cyto_P = protein_image * (label_mark == (i + 1)) * (lipid_image > 0.05)

            # 确定脂滴的阈值
            thresh_ldrop = self.lipid_threshold(cell_i_L) + 0.3

            # 计算灰度之和
            sum_gray_L = cell_i_L.sum()
            sum_gray_P = cell_i_P.sum()
            sum_gray_cyto_L = (cell_i_cyto_L).sum()
            sum_gray_cyto_P = (cell_i_cyto_P).sum()

            if core_features['nm_ratio'][i] < 0.1:
                sum_gray_Ldrop = 0
            else:
                sum_gray_Ldrop = ((cell_i_L >= thresh_ldrop) * cell_i_L).sum()
                lipid_mask += ((cell_i_L >= thresh_ldrop) * 1).astype("uint8")

            # 计算细胞面积
            area_i = (label_mark == (i + 1)).sum()
            area_i_cyto = ((label_mark == (i + 1)) * (lipid_image > 0.05)).sum()

            cell_i = (lipid_image + 1) * (label_mark == (i + 1))
            cytoplasm_area = np.where(cell_i > 1.05)[0].shape[0]

            if cytoplasm_area <= 0:  # 若计算出的细胞质太小，明显不合理，则滤掉
                cyto_imaging_L = 0
                cyto_imaging_P = 0
            else:
                cyto_imaging_L = round(sum_gray_cyto_L / area_i_cyto, 3)
                cyto_imaging_P = round(sum_gray_cyto_P / area_i_cyto, 3)

            # 计算成像特征，保留3位小数
            imaging_L = round(sum_gray_L / area_i, 3)
            imaging_P = round(sum_gray_P / area_i, 3)
            imaging_Ldrop = round(sum_gray_Ldrop / (area_i * self.percentage_lipid), 3)

            # 储存于DataFrame
            imaging_feature.loc[i] = [cyto_imaging_L, cyto_imaging_P, imaging_L, imaging_P, imaging_Ldrop]

        return imaging_feature, lipid_mask

    def blob_detect(self, label_mark, image_mask_lipid):
        """
        斑点检测
        :param label_mark: cell label mark
        :param image_mask_lipid: lipid image (remove background)
        :return: blob feature in DataFrame format
        """

        cell_num = np.max(label_mark)
        blob_feature = pd.DataFrame(columns=['Blob_num', 'Blob_area'])

        # 预处理
        image_mask_lipid = image_mask_lipid * 255
        # 将浮点数转为整数
        img = image_mask_lipid.astype(np.uint8)

        # 设置斑点检测的参数
        params = cv2.SimpleBlobDetector_Params()

        # 核心参数
        params.minThreshold = 60  # 亮度最小阈值控制
        params.maxThreshold = 255  # 亮度最大阈值控制
        params.thresholdStep = 1  # 亮度阈值的步长控制，越小检测出来的斑点越多

        # 颜色控制
        params.filterByColor = True

        # params.blobColor = 0 #只检测黑色斑点
        params.blobColor = 255  # 只检测白色斑点

        # 像素面积大小控制
        params.filterByArea = True
        # params.minArea = 20
        params.maxArea = 1000

        # 圆度控制，圆度=(4π×面积)/(周长^2)
        # params.filterByCircularity = True
        # params.minCircularity = 0.5
        # 凸度控制，凸度 = (斑点的面积/斑点凸包的面积)
        # params.filterByConvexity = True
        # params.minConvexity = 1
        # 惯性率控制
        # params.filterByInertia = True
        # params.minInertiaRatio = 0.2 #圆形的惯性率等于1，惯性率越接近1，圆度越高

        # 创建斑点检测器
        detector = cv2.SimpleBlobDetector_create(params)

        # 每一次循环计算一个细胞的成像特征
        for i in range(cell_num):

            # 选中第i号细胞
            cell_i = img * (label_mark == (i + 1))

            # 将图像扩大四倍，以便识别小斑点
            cell_i = cv2.resize(cell_i, (800, 800), cv2.INTER_LINEAR)

            # 检测斑点
            keypoints = detector.detect(cell_i)

            # 报告斑点数量
            LD_num = len(keypoints)
            LD_area = 0
            for ld in range(LD_num):
                LD_area = LD_area + np.pi * (keypoints[ld].size) ** 2 / 4
            # print('共检测出{}个斑点'.format(LD_num))

            # 储存结果
            blob_feature.loc[i] = [LD_num, LD_area]

            # # 绘制检测结果图
            # im_with_keypoints=cv2.drawKeypoints(cell_i, keypoints, np.array([]),
            #                 (0, 0, 255),cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            # plt.figure()
            # plt.imshow(cv2.cvtColor(im_with_keypoints, cv2.COLOR_BGR2RGB))
            # plt.axis('off')
            # plt.title('Blob Detection')
            # plt.show()

        return blob_feature

    def __call__(self, image_lipid, image_protein, label_mark, feature_save_path):
        # 创建一个储存所有统计结果的DataFrame
        cell_analysis_result = pd.DataFrame()

        # # Two-Colour绘制，归一化图像
        image_mask_protein, image_mask_lipid, image_merge_protein_lipid = self.two_colour_image(image_lipid,
                                                                                                image_protein,
                                                                                                label_mark)
        # if self.debug:
        #     cv2.imwrite(feature_save_path.replace(".csv", "image_mask_protein.jpg"), image_mask_protein * 255)
        #     cv2.imwrite(feature_save_path.replace(".csv", "image_mask_lipid.jpg"), image_mask_lipid * 255)
        cv2.imwrite(feature_save_path.replace(".csv", "image_two_color.jpg"),
                    image_merge_protein_lipid * 255)

        # Step 1：基于分割结果，提取形态特征
        A_morphology_features = self.morphology_feature(label_mark)

        # Step 2：基于分割结果、脂质通道图像，提取细胞核特征
        A_core_features = self.nuclear_feature(image_mask_lipid, image_mask_protein, label_mark,
                                               debug_save_path=feature_save_path.replace(" P 791.8nm ", " L 796.8nm "))

        # Step 3：基于分割结果、脂质通道图像、形态特征，提取脂滴特征
        A_ldrop_features, lipid_mask = self.lipid_feature(image_mask_lipid, label_mark,
                                                          A_morphology_features, A_core_features)

        if self.debug:
            cv2.imwrite(feature_save_path.replace(" P 791.8nm ", " L 796.8nm ").replace(".csv", "lipid_mask.jpg"),
                        cv2.merge([(1 - lipid_mask) * image_mask_lipid * 255,
                                   (1 - lipid_mask) * image_mask_lipid * 255,
                                   ((1 - lipid_mask) * image_mask_lipid + lipid_mask) * 255]))
        cv2.imwrite(feature_save_path.replace(" P 791.8nm ", " L 796.8nm ").replace(".csv", "lipid_mask.jpg"),
                    lipid_mask * 255)

        # Step 4：基于分割结果、脂质通道图像、蛋白质通道图像，计算蛋白质-脂质比
        A_ratio_PL = self.ratio_of_protein_lipid(label_mark, image_mask_protein, image_mask_lipid)

        # Step 5：基于分割结果、脂质原始成像、蛋白质原始成像，计算成像特征
        A_imaging_features, lipid_mask_raw = self.imaging_feature(label_mark, image_lipid, image_protein,
                                                                  A_core_features)

        # if self.debug:
        #     cv2.imwrite(feature_save_path.replace(" P 791.8nm ", " L 796.8nm ").replace(".csv","lipid_mask_raw.jpg"),
        #         cv2.merge([(1-lipid_mask_raw)*image_mask_lipid*255,
        #                    (1-lipid_mask_raw)*image_mask_lipid*255,
        #                    ((1-lipid_mask_raw)*image_mask_lipid+lipid_mask_raw)* 255]))

        # Step 6：基于分割结果、脂质通道图像，进行斑点探测

        # A_blob_detect = self.blob_detect(label_mark, image_mask_lipid)

        # Step 7：合并所有的分析结果DataFrame
        # cell_analysis_result = pd.concat([A_morphology_features,A_core_features,
        #                                   A_ldrop_features, A_imaging_features,
        #                                   ], axis=1)
        cell_analysis_result = pd.concat([A_morphology_features, A_core_features,
                                          A_ldrop_features, A_ratio_PL,
                                          A_imaging_features], axis=1)

        # Step 7：导出为excel表
        # cell_analysis_result = cell_analysis_result.drop(
        #     columns=['centroid-0', 'centroid-1', 'orientation',
        #              'Ldrop_to_center', 'relative_d', 'core_area', 'nm_ratio', 'Ratio_PL_1', 'Ratio_LP_1',
        #              'Ratio_PL_2', 'equivalent_diameter'])

        cell_analysis_result.reset_index(inplace=True, drop=True)  # 将索引改为自然数
        cell_analysis_result.to_csv(feature_save_path)  # 保存到指定位置

        return cell_analysis_result


if __name__ == "__main__":
    from glob import glob
    import os

    # path = "./data/bladder_cancer_spia/data_20220602_Mulity/negative/BPH"
    # path = "./data/bladder_cancer_spia/data_20220602_Mulity/positive/BC"

    # # 细胞特征提取
    # example_path_list = glob(path + "/*")
    # for i in range(len(example_path_list)):
    path = "./data/test/correct_case/BC20"
    image_p_path_list = glob(path + "/* P *.txt")
    for j in range(len(image_p_path_list)):
        print(j)
        name_txt = image_p_path_list[j].rsplit("\\", -1)[-1]
        image_l_path = image_p_path_list[j].replace(" P 791.8nm ", " L 796.8nm ")
        if not os.path.exists(image_l_path):
            continue
        mask_path = image_p_path_list[j].replace(".txt", " result postprocessing.png")
        feature_save_path = path + "/" + name_txt.split(".txt")[0] + ".csv"

        image_l = np.loadtxt(image_l_path)
        image_p = np.loadtxt(image_p_path_list[j])
        label_mark = cv2.imread(mask_path, 0)
        # print(mask_path)
        analysis_cell = Cell_Feature_Compute_Two_Channels(debug=True)
        analysis_cell(image_protein=image_p, image_lipid=image_l, label_mark=label_mark,
                      feature_save_path=feature_save_path)
