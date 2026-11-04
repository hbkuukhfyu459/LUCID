from sklearn.svm import SVC, NuSVC, LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier,Lasso, LinearRegression
from sklearn.model_selection import train_test_split, LeaveOneOut
from sklearn import manifold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
import shap
def draw_manifold(n_sample, t_sample):
    embed = manifold.Isomap(n_components=2)
    # embed = manifold.MDS(n_components=2, random_state=233)
    # embed = manifold.TSNE(n_components=2, random_state=233)

    trans = embed.fit_transform(np.vstack((n_sample, t_sample)))
    n_trans = trans[:n_sample.shape[0], :]
    t_trans = trans[n_sample.shape[0]:, :]
    n_num = n_trans.shape[0]
    t_num = t_trans.shape[0]
    n_trans = np.hstack((np.reshape(range(n_num), (n_num, 1)), n_trans))  # add case_cell_num
    t_trans = np.hstack((np.reshape(range(t_num), (t_num, 1)), t_trans))
    n_trans = n_trans[np.lexsort((n_trans[:, 1],))]  # sort according to x coordinate
    t_trans = t_trans[np.lexsort((t_trans[:, 1],))]
    plt.scatter(t_trans[:, 1], t_trans[:, 2], c='red')
    plt.scatter(n_trans[:, 1], n_trans[:, 2], c='blue')
    # plt.xlim([-20, 35])
    # plt.ylim([-25, 20])
    plt.show()


def draw_kde(n_sample, t_sample, n_all, t_all):
    embed = manifold.Isomap(n_components=2).fit(np.vstack((n_sample, t_sample)))
    n_all_trans = embed.transform(n_all)
    t_all_trans = embed.transform(t_all)
    for all_trans in (n_all_trans, t_all_trans, np.vstack((n_all_trans, t_all_trans))):
        sns.kdeplot(x=all_trans[:, 0], y=all_trans[:, 1], fill=True, cmap='Spectral', cbar=True)
        plt.xlim([-20, 35])
        plt.ylim([-25, 20])
        plt.show()


def draw_scatter_with_label(x, y, case_nu=None, case_lab=None, emphasis=None):
    """
    :param x: feature values
    :param y: labels of each instance
    :param case_nu: case to which each instance belongs (None: not drawn boundary)
    :param case_lab: labels of each case (None: not draw boundary)
    :param emphasis: idx of case in case_lab to draw for emphasis (case and case_lab can't be None)
    """
    colors = ['blue', 'red']

    if case_nu is None or case_lab is None:
        plt.scatter(x[y == 1, 0], x[y == 1, 1], c='red', alpha=0.2)
        plt.scatter(x[y == 0, 0], x[y == 0, 1], c='blue', alpha=0.2)
    else:
        case_lab = np.int32(case_lab)
        case_nu = np.int32(case_nu)
        case_unique = pd.unique(case_nu)
        _case_count = case_unique.size
        for i in range(case_lab.size):
            case_idx = case_unique[i]
            if emphasis is None or i == emphasis:
                alpha = 1.0
            else:
                alpha = 0.05
            case_x = x[case_nu == case_idx, :]
            case_y = y[case_nu == case_idx]
            plt.scatter(case_x[case_y == 1, 0], case_x[case_y == 1, 1], c='red', alpha=alpha)
            plt.scatter(case_x[case_y == 0, 0], case_x[case_y == 0, 1], c='blue', alpha=alpha)
            rect = plt.Rectangle((np.min(case_x[:, 0]), np.min(case_x[:, 1])),
                                 np.max(case_x[:, 0]) - np.min(case_x[:, 0]),
                                 np.max(case_x[:, 1]) - np.min(case_x[:, 1]),
                                 edgecolor=colors[case_lab[i]],
                                 facecolor='none', alpha=alpha)
            plt.gca().add_patch(rect)
    plt.xlim([-75, 125])
    plt.ylim([-45, 40])
    plt.show()


def mil_train(train_X, train_idx, train_case_label, train_inst_label):  # as mi-SVM
    # the first SVC to initiate each instance's label
    clf = NuSVC(nu=0.5, kernel='linear')
    X_MI = np.zeros((train_case_label.size, train_X.shape[1]))
    Y_MI = np.zeros(train_case_label.size)
    for i in range(train_case_label.size):
        case_X_train = train_X[train_idx[i]:train_idx[i + 1], :]
        if train_case_label[i] == 0:
            case_X_MI = np.mean(case_X_train, axis=0)  # negative bag: label its centroid as negative
        else:
            signi_idx = np.argmax(np.linalg.norm(case_X_train, axis=1))
            case_X_MI = case_X_train[signi_idx, :]  # positive bag: label the most positive instance as positive
        X_MI[i, :] = case_X_MI
        Y_MI[i] = train_case_label[i]
    clf.fit(X_MI, Y_MI)
    train_Y = clf.predict(train_X)

    pred_inst_old = np.zeros(train_Y.size)
    iteration = 1
    # train classifier
    while True:
        # instance prediction -> case prediction
        case_pred_train = np.array([bool(np.sum(train_Y[train_idx[i]:train_idx[i + 1]]))
                                    for i in range(train_case_label.size)])
        case_pred_train = np.double(case_pred_train)

        train_Y[train_inst_label == 0] = 0  # labels of instance in negative cases should be negative

        if len(np.where((1 - case_pred_train) * train_case_label == 1)[
                   0]) > 0:  # a positive case is classified as negative
            prob = clf.decision_function(train_X)
            locs = np.where((1 - case_pred_train) * train_case_label == 1)[0]
            for loc in locs:  # point with the largest discrimination is assigned as positive
                prob_case = prob[train_idx[loc]:train_idx[loc + 1]]
                prob_case_argmax = np.argmax(prob_case)
                train_Y[train_idx[loc] + prob_case_argmax] = 1

        if iteration == 1:
            # clf = SVC(C=0.1, kernel='poly')
            clf = LogisticRegression(max_iter=1000, C=0.01, solver='lbfgs')
        clf.fit(train_X, train_Y)  # fit after modifying prediction
        pred_inst_new = clf.predict(train_X)

        if (pred_inst_new == pred_inst_old).all():
            # update prediction and case, stop iteration
            break
        else:
            pred_inst_old = pred_inst_new

        train_Y = pred_inst_new.copy()  # prediction as well as new label
        iteration += 1

    case_pred_train = np.array(
        [bool(np.sum(train_Y[train_idx[i]:train_idx[i + 1]])) for i in range(train_case_label.size)])
    case_pred_train = np.double(case_pred_train)
    print('Training Accuracy:' + str(np.sum(case_pred_train == train_case_label) / train_case_label.size))

    # train_Y_prob = clf.predict_proba(train_X)[:, 1]
    # train_case_prob = np.array(
    #     [np.max(train_Y_prob[train_idx[i]:train_idx[i + 1]]) for i in range(train_case_label.size)])

    # return train_Y, clf, train_case_prob
    return clf


def mil_v2_train(clf, train_X, train_idx, train_case_label, train_inst_label, k=1, max_iters=100):  # as MI-SVM
    train_Y = initiate_labels(train_X, train_inst_label)
    # 2.4: C=0.1,solver='liblinear'
    clf.fit(train_X, train_Y)

    train_mask_old = np.zeros(train_X.shape[0], dtype='bool')
    iteration = 1
    # train classifier
    while True:
        # update instances and labels for training
        train_mask_new = np.zeros(train_X.shape[0], dtype='bool')  # select partial instances (bool=True) for training
        for i in range(train_idx.size - 1):  # the ith case
            if train_case_label[i] == 0:
                train_Y[train_idx[i]:train_idx[i + 1]] = 0  # rectify labels
                train_mask_new[train_idx[i]:train_idx[i + 1]] = True  # include all instances in each negative bag
            else:
                prob_Y = clf.decision_function(train_X)
                prob_Y_case = prob_Y[train_idx[i]:train_idx[i + 1]]
                prob_Y_case_argmax_k = np.argsort(prob_Y_case)[-k:]  # most significant instance in each positive bag
                for prob_Y_case_argmax in prob_Y_case_argmax_k:
                    train_Y[train_idx[i] + prob_Y_case_argmax] = 1  # the same with negative bags
                    train_mask_new[train_idx[i] + prob_Y_case_argmax] = True

        # if iteration == 1:
        #     # clf = SVC(C=1.0, kernel='rbf')
        #     clf = LogisticRegression(max_iter=1000, C=0.01, solver='liblinear')

        if (train_mask_new == train_mask_old).all():  # check whether to end iteration
            break
        else:
            clf.fit(train_X[train_mask_new, :], train_Y[train_mask_new])
            train_mask_old = train_mask_new
        iteration += 1
        if iteration > max_iters:  # converge failed, stop iteration
            break

    train_Y = clf.predict(train_X)  # update all labels
    train_case_pred = np.array(
        [bool(np.sum(train_Y[train_idx[i]:train_idx[i + 1]])) for i in range(train_case_label.size)])
    train_case_pred = np.double(train_case_pred)
    print('Training Accuracy:' + str(np.sum(train_case_pred == train_case_label) / train_case_label.size))

    # train_Y_prob = clf.predict_proba(train_X)[:, 1]
    # train_case_prob = np.array(
    #     [np.max(train_Y_prob[train_idx[i]:train_idx[i + 1]]) for i in range(train_case_label.size)])

    return clf


def mi_train(clf, train_X, train_idx, train_case_label, train_inst_label, idx, file_n, n_estimators, learning_rate, max_depth, init_label_train=None, k=2):  
    # ================= 初始标签设置 =================
    if init_label_train is not None:
        train_Y = init_label_train.copy()
    else:
        train_Y = initiate_labels(train_X, train_inst_label)

    train_Y[train_inst_label == 0] = 0
    
    # 增加除0保护，避免在特殊切分下阳性实例被洗空导致报错
    pos_count = (train_Y == 1).sum()
    scale_weight = (train_Y == 0).sum() / pos_count if pos_count > 0 else 1.0
    
    # classifier = LogisticRegression(max_iter=100, C=1.0, solver='lbfgs')

        # classifier = SVC(max_iter=100, C=1.0, kernel='rbf', probability=True)
    clf = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, objective='binary:logistic', max_depth=max_depth, scale_pos_weight=scale_weight)
    # clf = LogisticRegression(max_iter=100, C=1.0, solver='lbfgs', class_weight='balanced')
    clf.fit(train_X, train_Y)
    
    max_iters = 100
    pred_inst_old = np.zeros(train_Y.size)
    iteration = 1
    
    # ================= 迭代训练 =================
    while True:
        print('Iteration:', iteration)
        
        # 1. 预测当前所有实例的概率
        prob_Y = clf.predict_proba(train_X)
        prob_Y_pos = prob_Y[:, 1]
        
        # 2. 采用 Top-K 策略计算包概率：取最大的 k 个实例概率的平均值
        case_prob_train = np.zeros(train_case_label.size)
        for i in range(train_case_label.size):
            prob_case = prob_Y_pos[train_idx[i]:train_idx[i + 1]]
            k_actual = min(k, len(prob_case)) # 防止有些包的实例数小于 k
            # 对该包内实例概率排序，取最后 k_actual 个（即最大的 k 个）求均值
            case_prob_train[i] = np.mean(np.sort(prob_case)[-k_actual:])
        
        # 根据包概率生成包预测结果（阈值为 0.5）
        case_pred_train = (case_prob_train >= 0.5).astype(np.double)
        
        # 强制把负包里的实例标签归0
        train_Y[train_inst_label == 0] = 0  
        
        # 3. 训练过程中当包分类错误时（正包被错分为负包）
        if len(np.where((1 - case_pred_train) * train_case_label == 1)[0]) > 0:
            locs = np.where((1 - case_pred_train) * train_case_label == 1)[0]  # 获取错分的包索引
            for loc in locs:  
                prob_case = prob_Y_pos[train_idx[loc]:train_idx[loc + 1]]
                k_actual = min(k, len(prob_case))
                
                # 获取该包内概率最大的 Top-K 实例的相对索引
                top_k_indices = np.argsort(prob_case)[-k_actual:]
                
                # 修改这 Top-K 个实例的标签为 1
                train_Y[train_idx[loc] + top_k_indices] = 1

        # 重新拟合模型
        pos_count = (train_Y == 1).sum()
        scale_weight = (train_Y == 0).sum() / pos_count if pos_count > 0 else 1.0
        clf = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, objective='binary:logistic', max_depth=max_depth, scale_pos_weight=scale_weight)
        # clf = LogisticRegression(max_iter=100, C=1.0, solver='lbfgs', class_weight='balanced')
        # clf = SVC(max_iter=500, C=1.0, kernel='rbf', probability=True, class_weight='balanced')
        clf.fit(train_X, train_Y)  
        
        # 获取新的实例级硬标签预测
        pred_inst_new = clf.predict(train_X)

        if (pred_inst_new == pred_inst_old).all():  # 两次预测结果不变则收敛
            break
        else:
            pred_inst_old = np.copy(pred_inst_new)
            train_Y = np.copy(pred_inst_new)  
            
        if iteration > max_iters:  
            break
        iteration += 1

    # ================= 循环结束，计算最终准确率 =================
    prob_Y_pos = clf.predict_proba(train_X)[:, 1]
    case_prob_train = np.zeros(train_case_label.size)
    for i in range(train_case_label.size):
        prob_case = prob_Y_pos[train_idx[i]:train_idx[i + 1]]
        k_actual = min(k, len(prob_case))
        case_prob_train[i] = np.mean(np.sort(prob_case)[-k_actual:])
        
    train_case_pred = (case_prob_train >= 0.5).astype(np.double)
    
    print('Training Accuracy:' + str(np.sum(train_case_pred == train_case_label) / train_case_label.size), file=f)

    return clf



def initiate_labels(train_X, train_inst_label):
    # split instances in positive bags into positive and negative (pseudo-label)
    train_Y = train_inst_label.copy()
    positive_bags_inst = train_X[train_inst_label == 1, :]
    neigh = NearestNeighbors(n_neighbors=10, radius=0.4).fit(train_X)
    _, indices = neigh.kneighbors(positive_bags_inst)
    pos_locs = np.where(train_inst_label == 1)[0]
    for i in range(pos_locs.size):
        indices_i = indices[i, :]
        pos_neigh_num = np.sum(train_inst_label[indices_i])
        if pos_neigh_num > 8:
            train_Y[pos_locs[i]] = 1.0
        else:
            train_Y[pos_locs[i]] = 0.0
    return train_Y


def draw_prob_distri(prob, case, label, test, margin):
    """
    :param prob: probabilities of each point
    :param label: label of each case
    :param case: which case each point belongs to
    :param test: which case is being tested
    :param margin: indices of margin cases
    """
    label_ = label.copy().astype(np.float32)
    for m_idx in margin:
        locs = np.where(case == m_idx)[0].astype(int)
        label_[locs] = 0.5 * label_[locs] + 0.25
    plt.figure(figsize=(12, 5))
    plt.scatter(case, prob, c=label_)
    for c in np.unique(case):
        c_max = np.max(prob[case == c])
        plt.scatter(c, c_max, c='red')
    plt.plot((test, test), (0, 1), c='orange', linestyle='--')
    plt.plot((0, np.max(case)), (0.5, 0.5), c='blue', linestyle='--')
    plt.show()


def run(f, file_path="Analysismil/new_vt1_fth_feat_3_1_LD_feat_PCAwithPositive_mil.xlsx", init_label_path=None, save_dir=None, n_cases=80, std_flag=False,  n_estimators=500, learning_rate=0.1, max_depth=3, init_label_index=0, topk=1):
    if save_dir is None:
        save_dir = 'test'
    """ADJUST"""
    
    featureData = pd.read_excel(file_path)
    case_num = featureData.iloc[:, 4].values
    Y_bag = featureData.iloc[:, 5].values  # label of bag to which each instance belongs
    X = featureData.iloc[:, 6:].values  # case nums, case labels and feature vectors
    if std_flag:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    # ================= 修改开始 =================
    # 读取外部传入的初始标签矩阵 (n, 1)
    if init_label_path is not None:
        # 假设该文件第一列即为标签，不带表头。根据实际情况可调整 header=None 或 header=0
        init_labels_df = pd.read_excel(init_label_path, header=0).iloc[:, init_label_index] 
        initial_labels_all = init_labels_df.values.flatten()
        if len(initial_labels_all) != X.shape[0]:
            raise ValueError(f"初始化标签长度 ({len(initial_labels_all)}) 与特征数据实例总数 ({X.shape[0]}) 不匹配！")
    else:
        initial_labels_all = None
    # ================= 修改结束 =================

    case_count, idx = np.unique(case_num, return_index=True)  # idx : index of 1st instance of each case
    case_count = int(np.max(case_count) + 1)  # case_count : total number of cases
    case_label = Y_bag[idx]  # case_label : label of each case
    idx = np.append(idx, Y_bag.size)  # append idx with total number of instances to facilitate loading the last case

    """ADJUST"""
    # data split
    M_case_idx = list(range(0, n_cases))  # (36)  test
    NT_case_idx = []
    M_case_label = case_label[M_case_idx]

    test_case_idx = M_case_idx
    test_case_label = M_case_label

    case_prob_test = np.zeros(len(test_case_idx))
    case_pred_test = np.zeros(len(test_case_idx))
    feature_importance = []
    
    for fold in range(len(test_case_idx)):
        print('Fold:' + str(fold))
        print('Fold:' + str(fold), file=f)
        case_idx_test = np.array([test_case_idx[fold]])
        case_label_test = np.array([test_case_label[fold]])

        case_idx_train = np.array([test_case_idx[j] for j in range(len(test_case_idx)) if j != fold])
        case_label_train = case_label[case_idx_train]

        X_train = np.vstack(list((X[idx[i]:idx[i + 1]] for i in case_idx_train)))  # extract training/test set by indices
        X_test = np.vstack(list((X[idx[i]:idx[i + 1]] for i in case_idx_test)))

        idx_train = np.zeros(case_idx_train.size + 1, dtype='int')  # indices of 1st instance of each case in training/test set
        idx_test = np.zeros(case_idx_test.size + 1, dtype='int')
        inst_label_train = np.zeros(X_train.shape[0])  # instance labels in training/test set, equal to belonging case
        inst_label_test = np.zeros(X_test.shape[0])
        
        # ================= 修改开始 =================
        # 为当前 Fold 建立初始化标签容器
        init_label_train_fold = np.zeros(X_train.shape[0]) if initial_labels_all is not None else None
        # ================= 修改结束 =================

        for i in range(1, case_idx_train.size + 1):
            idx_train[i] = idx_train[i - 1] + idx[case_idx_train[i - 1] + 1] - idx[case_idx_train[i - 1]]
            inst_label_train[idx_train[i - 1]:idx_train[i]] = case_label_train[i - 1]
            
            # ================= 修改开始 =================
            # 同步切分并赋值初始标签
            if initial_labels_all is not None:
                start_orig_idx = idx[case_idx_train[i - 1]]
                end_orig_idx = idx[case_idx_train[i - 1] + 1]
                init_label_train_fold[idx_train[i - 1]:idx_train[i]] = initial_labels_all[start_orig_idx:end_orig_idx]
            # ================= 修改结束 =================

        for i in range(1, case_idx_test.size + 1):
            idx_test[i] = idx_test[i - 1] + idx[case_idx_test[i - 1] + 1] - idx[case_idx_test[i - 1]]
            inst_label_test[idx_test[i - 1]:idx_test[i]] = case_label_test[i - 1]

        case_num_train = np.zeros(X_train.shape[0])  # case to which each instance belongs in training/test set
        case_num_test = np.zeros(X_test.shape[0])
        for i in range(idx_train.size - 1):
            case_num_train[idx_train[i]:idx_train[i + 1]] = case_idx_train[i]
        for i in range(idx_test.size - 1):
            case_num_test[idx_test[i]:idx_test[i + 1]] = case_idx_test[i]

        classifier = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, objective='binary:logistic', max_depth=max_depth)

        # ================= 修改开始 =================
        # 传入切割好的 init_label_train_fold
        classifier = mi_train(classifier, X_train, idx_train,
                              case_label_train, inst_label_train, idx, fold, 
                              n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                              init_label_train=init_label_train_fold, k=topk)
        # ================= 修改结束 =================

        # feature_importance.append(classifier.feature_importances_)
            # ================= 修改开始：使用 SHAP 计算特征重要性 =================
        # 创建 SHAP 解释器（适用于 XGBoost 等树模型）
        explainer = shap.TreeExplainer(classifier)

        # 计算训练集上的 SHAP 值（样本数较多，重要性估计更稳定）
        shap_values = explainer.shap_values(X_train)

        # 兼容不同 shap 版本：可能返回 list（二分类时为单元素列表），取第一个元素
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        # 每个特征的平均绝对 SHAP 值作为重要性
        shap_importance = np.abs(shap_values).mean(axis=0)

        # 将 SHAP 重要性添加到列表中
        feature_importance.append(shap_importance)
        # ================= 修改结束 =================

        prob_test = classifier.predict_proba(X_test)[:, 1]
        Y_test = classifier.predict(X_test)
        case_pred_test[fold] = np.double(bool(np.sum(Y_test)))
        case_prob_test[fold] = np.max(prob_test)
        
        # marker cell target
        A_result = pd.DataFrame(np.array(Y_test))
        A_result.to_excel(save_dir + '/' + 'MIL' + str(fold) + '.xlsx')
        A_prob_result = pd.DataFrame(np.array(prob_test))
        A_prob_result.to_excel(save_dir + '/' + 'MIL_prob' + str(fold) + '.xlsx')

        print(str(fold) + 'Test probability:' + str(case_prob_test[fold]),file=f)
        print(str(fold) + 'Test prediction:' + str(case_pred_test[fold]), file=f)
        print(str(fold) + 'Test label:' + str(case_label_test[0]), file=f)

    # ... 以下保持不变 ...
    feature_importance = np.concatenate(feature_importance)
    feature_importance = feature_importance.reshape(n_cases, -1)
    feature_importance_mean = feature_importance.mean(axis=0).reshape(1, -1)
    feature_importance_std = feature_importance.std(axis=0).reshape(1, -1)

    df = pd.DataFrame(np.concatenate([feature_importance, feature_importance_mean, feature_importance_std]).T)
    df.to_excel(save_dir + '/' + 'MIL_feature_importance.xlsx')

    acc = np.sum(case_pred_test == test_case_label) / test_case_label.size
    sens = np.sum((case_pred_test == test_case_label) * (test_case_label == 1)) / np.sum(test_case_label == 1)
    spec = np.sum((case_pred_test == test_case_label) * (test_case_label == 0)) / np.sum(test_case_label == 0)
    print('total Test accuracy:' + str(acc), file=f)
    print('total Test sensitivity' + str(sens), file=f)
    print('total Test specificity' + str(spec), file=f)
    auc_val = roc_auc_score(test_case_label, case_prob_test) # 修改为了防止与 sklearn.metrics.auc 命名冲突
    print('total Test AUC:' + str(auc_val), file=f)
    fpr, tpr, thresholds = roc_curve(M_case_label, case_prob_test, pos_label=1)

    roc_auc = auc_val  # 计算auc的值
    plt.figure(figsize=(4, 4))
    print('threshold', thresholds, file=f)
    print('1-Specificity', fpr, file=f)
    print('Sensitivity', tpr, file=f)
    plt.plot(fpr, tpr, color='darkorange', lw=3)
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('1-Specificity')
    plt.ylabel('Sensitivity')
    plt.title('ROC Curve (AUC = {})'.format(round(roc_auc, 3)))
    plt.savefig(save_dir + '/ROC_curve.png')
    plt.close() # 释放内存


import os


if __name__ == '__main__':
    root_path ='./data/PCA_with_RawData'
    file_list = np.array([f for f in os.listdir(root_path) if os.path.isfile(os.path.join(root_path, f)) and f.endswith('.xlsx') and 'coef_pca' not in f])
    
    # ================= 修改开始 =================
    # 定义外部初始化标签矩阵文件路径（请替换为您的实际路径）
    # 要求为Excel格式，且第一列是对应原数据顺序的初始化标签 (0 或 1)
    init_label_file = './data/PCA_with_RawData/initial_labels/initial_labels.xlsx'
    # ================= 修改结束 =================

    StandardScaler_Flag = False
    n_estimators_i = 200
    learning_rate_i = 0.05
    max_depth_i = 10
    init_label_index = 0
    topk_list = [5]

    n_estimators_list = [200]
    learing_rate_list = [0.04]
    max_depth_list = [10]
    for top_k in topk_list:
        for StandardScaler_Flag in [True]:
            for init_label_index in [12]:
                # if StandardScaler_Flag==False and init_label_index==0:
                #     continue
                # if top_k==1 and init_label_index < 5:
                #     continue

                
                for learning_rate_i in learing_rate_list:
                    for n_estimators_i in n_estimators_list:
                        for max_depth_i in max_depth_list:
                            if n_estimators_i==200 and learning_rate_i==0.05 and max_depth_i==10:
                                continue

                            save_root_dir = f'./data/PCA_with_RawData/k_{top_k}initLabel_{init_label_index}_StandardScaler_{StandardScaler_Flag}/params-200-0.04-10'
                            
                            index = [0]
                            for file in file_list[index]:
                                keyword = file.replace(".xlsx", "")
                                print(keyword)
                                if not os.path.exists(save_root_dir):
                                    os.makedirs(save_root_dir)
                                save_dir = save_root_dir + '/' + keyword

                                if not os.path.exists(save_dir):
                                    os.makedirs(save_dir)
                                # else:
                                #     continue

                                with open(save_dir + '/output.txt', 'a') as f:
                                    run(f = f, 
                                        file_path=os.path.join(root_path, file), 
                                        init_label_path=init_label_file, # <--- 传入初始标签文件
                                        save_dir=save_dir, 
                                        std_flag=StandardScaler_Flag, 
                                        n_cases=80, 
                                        n_estimators=n_estimators_i, 
                                        learning_rate= learning_rate_i, 
                                        max_depth=max_depth_i,
                                        init_label_index=init_label_index,
                                        topk=top_k)
