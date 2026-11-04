import pandas as pd
from os.path import isfile, join, isdir
from os import listdir
import numpy as np
from sklearn.decomposition import PCA, IncrementalPCA
import os
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from sklearn.cluster import KMeans

def PCA_on_all_patients(ImagePATH, file_path_neg, file_path_pos, save_path, index_list):

    onlyfiles_neg = [f for f in listdir(file_path_neg) if isfile(join(file_path_neg, f)) and '~$' not in f and f.endswith('.xlsx')]
    onlyfiles_pos = [f for f in listdir(file_path_pos) if isfile(join(file_path_pos, f))and '~$' not in f and f.endswith('.xlsx')]

# # 阴性特征
    onlyfiles_Nor = []
    # for n in range(0, len(onlyfiles_neg)):
    #     Norpath = join(file_path_neg, onlyfiles_neg[n])
    #     onlyfiles_Nor.append([f for f in listdir(Norpath) if isdir(join(Norpath, f))])
    label_patient = []
    feature_patient = []
    PCA_Cluster_matrix = []
    sum_cell = []
    positive_cell =[]
    feature_negative = []
    feature_positive = []
    onlyfiles_negf = []
    filename = []


    # # 阴性特征
    for n in range(0, len(onlyfiles_neg)):

        feature_data = pd.read_excel(join(file_path_neg, onlyfiles_neg[n]))
        feature_data.reset_index(inplace=True, drop=True)
        info = feature_data.describe()
        feature_patient.append(feature_data.loc[:].to_numpy()[:, 1:23])
        feature_negative.extend(feature_data.loc[:].to_numpy()[:, 1:23])
        sum_cell.append(len(feature_data.loc[:].to_numpy()[:, 1]))
        label_patient.append(0)    # 没有区分 BPH Normal Calculus Urinary incontinence Cystitis
        filename.append(onlyfiles_neg[n])
    # 阳性特征
    neg_cell_number = np.sum(sum_cell)
    for n in range(0, len(onlyfiles_pos)):

        feature_data = pd.read_excel(join(file_path_pos, onlyfiles_pos[n]))
        feature_data.reset_index(inplace=True, drop=True)
        # feature_data.drop('Unnamed: 0', axis=1, inplace=True)
        info = feature_data.describe()
        feature_patient.append(feature_data.loc[:].to_numpy()[:, 1:23])
        feature_positive.extend(feature_data.loc[:].to_numpy()[:, 1:23])
        sum_cell.append(len(feature_data.loc[:].to_numpy()[:, 1]))
        positive_cell.append(len(feature_data.loc[:].to_numpy()[:, 1]))
        label_patient.append(1)
        filename.append(onlyfiles_pos[n])

    # 读取marker cell文件MIL0-79


    feature_num = 10  # pca 0 1
    import pandas
    # file tile
    featureData = pandas.DataFrame(columns=['img_name', 'case_cell_num', 'img_cell_num', 'case_num', 'case_label'] +
                                        ['feature_' + str(i) for i in range(1, feature_num+1)])

    case_num = -1
    img_name_list = []
    case_num_list = []
    case_label_list = []
    feature_Ldarray = []
    feature_posdarray = []



    # file details
    img_name = filename
    case_label = label_patient
    # K-PCA
    coef_pca = []
    n_p = 0
    for index, feature_pca in enumerate(feature_patient):

        # KPCA_result = pd.read_excel('testMIL/' + "MIL" + str(index) + '.xlsx')
        # cell_target = KPCA_result.loc[:].to_numpy()[:, 1]

        case_num = case_num + 1
        n_p = n_p + 1
        print('patient #', n_p)
        # Morphology / Composition / 2850 / 2930
        if len(index_list) == 1:
            add_features_sum = feature_pca[:, index_list[0][0]:index_list[0][1]]
        else:
            for i in range(len(index_list)):
                if i == 0:
                    add_features_sum = feature_pca[:, index_list[i][0]:index_list[i][1]]
                else:
                    add_features_sum = np.concatenate((add_features_sum, feature_pca[:, index_list[i][0]:index_list[i][1]]), axis=1)


        # add_features_sum = feature_pca[:, 11:16]  # LD
        # add_features_sum = feature_pca[:, 1:16]  # morph+LD
        # add_features_sum = feature_pca[:, 1:11]  # morph
        # add_features_sum = feature_pca[:, 11:22]  # comp
        # add_features_sum = feature_pca[:, 16:22]  # comp-LD
        # add_features_sum = feature_pca[:, 1:]  # all
        # add_features_sum = np.concatenate((feature_pca[:, 1:11],feature_pca[:, 16:22]), axis=1)  # all-LD
        # add_features_sum = np.concatenate((feature_pca[:, 1:10], feature_pca[:, 11:22]), axis=1)  # all-N/C
        # add_features_sum = np.concatenate((feature_pca[:, 1:8],
        #                                    feature_pca[:, 11:17], feature_pca[:, 19:22]), axis=1)  #all-N&C related

        # # feature_pro = np.stack((feature_pca[:,19], feature_pca[:,19],feature_pca[:,19]), axis=-1)
        for i in range(1):
            add_features_sum = np.concatenate((add_features_sum, add_features_sum), axis=1)

        # features_sum = np.array(feature_pca)
        # features_sum[np.isinf(features_sum)] = 0s
        # average
        # features_average = []
        # for i in range(5):
        #     features_average.append(np.average(features_sum[:, i]))
        #
        # PCA_Cluster_matrix.append(features_average)
        # pca = PCA(n_components=2, )
        # pca.fit(features_sum)
        # X_pca = pca.fit_transform(features_sum)

        # while len(add_features_sum) < 20: # cause cell_num incorrect
        #     add_features_sum = np.concatenate((add_features_sum, add_features_sum), axis=0)

        if index == 0:
            features_sum = add_features_sum
        else:
            features_sum = np.concatenate((features_sum, add_features_sum), axis=0)

        # umap
        # import umap.plot
        # modelum = umap.UMAP(n_components=10, min_dist=0.4, )
        # mapper = modelum.fit_transform(features_sum,)
        # mapperA = modelum.fit(PCA_Cluster_matrix, )

        # Raw
        # PCA_Cluster_matrix.append(features_sum)
        # Morphology
        # features_sum = features_sum[,1:6]

        case_cell_num = -1
        Data_sum = 0
        for i, cell_num in enumerate(sum_cell):
            if i < index:
                Data_sum = Data_sum + cell_num
        # PCA_result = []
        for nindex in range(add_features_sum.shape[0]):
            case_cell_num = case_cell_num + 1
            img_cell_num = case_cell_num
            data = [img_name[index], case_cell_num, img_cell_num, case_num, case_label[index]] + [0]*10
            featureData.loc[Data_sum+nindex, :] = data
            # PCA_result.append(data)

        # PCA_result = pd.DataFrame(np.array(X_pca))
        # if index < 54:
        #     PCA_result.to_excel('MIL/NegPca/' + onlyfiles_neg[index] + '.xlsx')
        # else:
        #     PCA_result.to_excel('MIL/PosPca/' + onlyfiles_pos[index - 54] + '.xlsx')
        # marker cell 特征统计

        # feature_pos = [img_name[index] , np.sum(np.array(feature_pca[:,11])*cell_target),np.sum(np.array(feature_pca[:,12]*cell_target)),
        #                np.sum(np.array(feature_pca[:,13]*cell_target)), np.sum(np.array(feature_pca[:,14]*cell_target)),np.sum(np.array(feature_pca[:,15]*cell_target)), np.sum(cell_target)]
        # feature_posdarray.append(feature_pos)

        # feature_LDs = [img_name[index] , np.sum(np.array(feature_pca[:,11])),np.sum(np.array(feature_pca[:,12])),
        #                np.sum(np.array(feature_pca[:,13])), np.sum(np.array(feature_pca[:,14])),np.sum(np.array(feature_pca[:,15])),sum_cell[index]]
        # feature_Ldarray.append(feature_LDs)

    columns_name = info.columns
    columns_name_new = []
    if len(index_list) == 1:
        columns_name_new = columns_name[index_list[0][0]:index_list[0][1]]
    else:
        for i in range(len(index_list)):
            if i == 0:
                columns_name_new = columns_name[index_list[i][0]:index_list[i][1]]
            else:
                columns_name_new = np.concatenate((columns_name_new, columns_name[index_list[i][0]:index_list[i][1]]),
                                                  axis=0)

    original_feature = pd.DataFrame(features_sum[:,:len(columns_name_new)], columns=columns_name_new)
    original_feature = pd.concat([featureData.iloc[:, :5], original_feature], axis=1)
    original_feature.to_excel(os.path.join(os.path.dirname(save_path), 'original_' + os.path.basename(save_path)))

    # pca
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(features_sum[neg_cell_number:])
    #
    # # 标准化整个数据集
    features_sum = scaler.transform(features_sum)

    pca = IncrementalPCA(n_components=10, batch_size=10)
    pca = pca.fit(features_sum[neg_cell_number:]) # PCA fitting with positive cases
    X_pca = pca.transform(features_sum)
    # coef_pca.append(pca.components_[0])
    PCA_Cluster_matrix.append(X_pca)    # PCA 0 1
    featureData.iloc[:, 5:15] = PCA_Cluster_matrix[0]

    featureData.to_excel(save_path)

    pca_components = pca.components_
    coef_pca = pd.DataFrame(np.array(pca_components)[:, :len(columns_name_new)], columns=columns_name_new)
    coef_pca.to_excel(os.path.join(os.path.dirname(save_path), 'coef_pca_' + os.path.basename(save_path)))

# feature_Ldarray = pd.DataFrame(np.array(feature_Ldarray))
# feature_Ldarray.to_excel('Analysismil/' + 'LDs_feature_sum' + '.xlsx')
# feature_posdarray = pd.DataFrame(np.array(feature_posdarray))
# feature_posdarray.to_excel('Analysismil/' + 'LDs_positive_test_feature_sum' + '.xlsx')


# print(sum(positive_cell))
# print(sum(sum_cell)) # 统计细胞数目
# print('done')

if  __name__ == '__main__':

    ImagePATH = './data/'
    file_path_neg = 'negative'
    file_path_pos = 'positive'
    save_dir = './data//PCA_StandardScaler/'
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    dict_ = {
            '1.all':  [[1, 21]],
            '2.LD': [[11, 16]],
            '3.morph': [[1, 11]],
            '4.comp': [[11, 21]],
            '5.morph+LD': [[1, 16]],
            '6.comp-LD': [[16, 21]],
            '7.all-LD': [[1, 11],
                        [16, 21]]
    }
        # add_features_sum = feature_pca[:, 11:16]  # LD
        # add_features_sum = feature_pca[:, 1:16]  # morph+LD
        # add_features_sum = feature_pca[:, 1:11]  # morph
        # add_features_sum = feature_pca[:, 11:22]  # comp
        # add_features_sum = feature_pca[:, 16:22]  # comp-LD
        # add_features_sum = feature_pca[:, 1:]  # all
        # add_features_sum = np.concatenate((feature_pca[:, 1:11],feature_pca[:, 16:22]), axis=1)  # all-LD
        # add_features_sum = np.concatenate((feature_pca[:, 1:10], feature_pca[:, 11:22]), axis=1)  # all-N/C
        # add_features_sum = np.concatenate((feature_pca[:, 1:8],
        #                                    feature_pca[:, 11:17], feature_pca[:, 19:22]), axis=1)  #all-N&C related

        # # feature_pro = np.stack((feature_pca[:,19], feature_pca[:,19],feature_pca[:,19]), axis=-1)
    count  = 0
    for k, v in dict_.items():
        print(k)
        # if count == 3:
        #     save_path = os.path.join(save_dir, 'new_vt1_fth_feat_3_1_' + k + '_feat_PCAwithPositive_mil.xlsx')
        #     PCA_on_all_patients(ImagePATH=ImagePATH, file_path_neg=os.path.join(ImagePATH, file_path_neg), file_path_pos=os.path.join(ImagePATH, file_path_pos), save_path=save_path,index_list=v)
            
        # count += 1
        
        save_path = os.path.join(save_dir, '' + k + '_feat_PCAwithPositive_mil.xlsx')
        PCA_on_all_patients(ImagePATH=ImagePATH, file_path_neg=os.path.join(ImagePATH, file_path_neg), file_path_pos=os.path.join(ImagePATH, file_path_pos), save_path=save_path,index_list=v)