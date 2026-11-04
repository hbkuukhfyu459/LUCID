# 代码整理说明 —— 保留/排除依据与整理思路

本文档说明本次从原始代码库（`feature_extract/`、`MIL-XGboosting/`、`YOLO/` 三个目录）中筛选、整理出 `LUCID_release/` 的**思路、依据**，以及**被排除的内容**，供期刊审稿与后续复现参考。

---

## 一、整理思路

论文的完整方法链条（Methods 一节）为：

1. 尿液样本前处理（去红细胞/胶原酶/NaHCO₃/低速离心）——**湿实验，无代码**；
2. 双色 SRS 成像（LabVIEW 硬件控制）——**专有/另行提供，无代码**；
3. 矩阵解混（脂质/蛋白）——嵌入在特征提取模块的系数矩阵中（`cell_feature_compute_two_channels.py`）；
4. **DS-Cellpose 单细胞分割**；
5. **YOLOv5 脂滴（LD）检测**；
6. **20 维单细胞特征提取**；
7. **PCA 降维 + MIL-XGBoosting 分类（留一交叉验证）**。

按照用户要求，本仓库**仅覆盖「模型推理 + 应用验证」阶段**，即上表加粗的第 4–7 步，以及支撑它们的图像前/后处理代码。

整理遵循三条原则：

- **最小必要**：只保留复现论文方法所必需的功能代码，剔除训练代码、无关项目代码、IDE/工具配置文件；
- **原样保留**：核心函数/类的设置与写法保持不变，仅在**必要处**新建了一个编排脚本 `run_inference.py` 用于统一调用核心类；
- **敏感信息清零**：清除所有硬编码绝对路径、账号、workspace 信息，避免数据/隐私泄露。

新文件夹按论文流水线重新组织为五个逻辑模块：`segmentation`、`yolov5`、`feature_extraction`、`classification`，并新增顶层 `run_inference.py` 与 `README.md`。

---

## 二、保留内容及依据

| 新目录/文件 | 来源 | 依据（论文对应） |
|---|---|---|
| `segmentation/model_deep_multiscale.py` | `feature_extract/deep_learning/model_deep_multiscale.py` | DS-Cellpose 网络定义（`CPnet_deep_multiscale`，含 DS 分支与多尺度融合），对应 Methods「Single-cell segmentation」 |
| `segmentation/test_one_image.py` | `feature_extract/deep_learning/test_one_image.py` | 分割推理类 `Test_One_Image`，对应「trained model → SRS image segmentation」 |
| `segmentation/utils/utils.py` | `feature_extract/deep_learning/utils/utils.py` | `generate_mask` 等 mask 后处理（Cellpose 风格细胞实例化），分割推理必需 |
| `segmentation/checkpoint/*.pt` | `feature_extract/deep_learning/checkpoint/` | 训练好的 DS-Cellpose 权重（`cell_pose_deep_multiscale_v2_checkpoint_final.pt`），推理必需 |
| `yolov5/detect.py` + `models/` + `utils/` | `YOLO/YOLOv5/` | YOLOv5 推理，对应 Methods「YOLOv5 model for LD detection」 |
| `yolov5/best.pt` | `YOLO/YOLOv5/best.pt` | 训练好的 LD 检测权重，推理必需 |
| `yolov5/data/spheroids/` | `YOLO/YOLOv5/data/spheroids/` | LD 检测数据集配置 + 5 张示例测试图，用于复现/验证 |
| `feature_extraction/image_preprocessing_utils.py` | `feature_extract/image_processing/image_preprocessing_utils.py` | txt→8bit 图像前处理编排 |
| `feature_extraction/image_preprocessing/*.py`（4 个） | 同名来源 | `txt2image`/`image_32bit_to_8bit`/`contrast_stretch`/`substracts_backgroud`，前处理必需子类 |
| `feature_extraction/image_postprocessing_utils.py` | `feature_extract/image_processing/image_postprocessing_utils.py` | 分割 mask→单细胞特征编排 |
| `feature_extraction/image_postprocessing/*.py`（4 个） | 同名来源 | `cell_feature_compute_two_channels`（20 维特征核心，含矩阵解混系数矩阵）、`cell_split`、`hole_filling`、`remove_edge_or_small_cell` |
| `classification/PCAmil_PCAonallpatients.py` | `MIL-XGboosting/PCAmil_PCAonallpatients.py` | PCA（`IncrementalPCA(n_components=10)`），对应 Methods「PCA」 |
| `classification/mil-with_InitLabel.py` | `MIL-XGboosting/mil-with_InitLabel.py` | MIL-XGBoosting + 留一交叉验证 + ROC，对应 Methods「MIL-XGBoosting classification」 |
| `classification/merge_feature.py` | `MIL-XGboosting/merge_feature.py` | 合并形态/组成/LD 三组特征，用于消融实验 |
| `classification/get_marker_cell_num.py` 等 5 个 | `MIL-XGboosting/` | 标记细胞（marker cell）统计/定位/ROC/汇总，对应 Results「Identification of significant marker cell」 |

---

## 三、被排除的内容及原因

### 1. 训练代码（论文范围之外）
- `feature_extract/deep_learning/train.py`、`deep_learning/deep_learning_utils.py`（训练编排）、`utils/dataload.py`、`utils/metrics_compute.py`、`utils/save_txt_result.py`、`utils/save_image_result.py` —— DS-Cellpose **训练**链路；
- `feature_extract/deep_learning/model.py`（CPnet）、`model_deep.py`（CPnet_deep）—— 未用于推理的旧版网络变体，DS-Cellpose 实际为 `model_deep_multiscale.py`；
- `YOLO/YOLOv5/train.py`、`val.py`、`export.py`、`hubconf.py`、`tutorial.ipynb`、`yolov5s.pt`（预训练主干，仅训练初始化用）—— YOLOv5 **训练**/导出链路；
- `feature_extract/data_augmentation/data_augment.py` —— 数据增强（训练用）。

### 2. 无关项目 / 通用样例代码
- `YOLO/YOLOv5/data/` 下的 COCO、VOC、Argoverse、GlobalWheat2020、Objects365、SKU-110K、VisDrone、xView 等 9 个通用数据集配置、`data/images`（bus/zidane 示例图）、`data/scripts`（下载脚本）——与本项目无关；
- `YOLO/YOLOv5/wandb/`（训练日志）、`note.txt`（训练命令备忘）、`models/hub/`、`utils/aws|docker|flask_rest_api|google_app_engine|loggers`、`utils/autoanchor|autobatch|benchmarks` —— 训练/部署/日志工具，非推理必需；
- `feature_extract/SRH_TEST/`（HE/lipid/protein 合成测试图）、`deep_learning/beihang_data/`（训练集图像）、`deep_learning/runs|save_result_image|save_result_txt`（训练产物）—— 训练/调试数据。

### 3. 旧版/未被本论文采用的分类器
- `feature_extract/data_analysis/` 下 `svm_classification.py`、`lda_classification.py`、`LR_classification.py`、`data_kmeans.py`、`data_pca.py`、`kmeans_cluster_result_show.py`、`roc_show.py`、`merge_csv_data.py`、`mean_feature_label.py`、`data_analysis_utils.py` 及 `svm.model/lda.model/LR.model` —— 早期 SVM/LDA/KMeans 分析链，论文最终采用 **MIL-XGBoosting**（位于 `MIL-XGboosting/`），此链已被替代。

### 4. 单通道旧版特征计算
- `feature_extract/image_processing/image_postprocessing/cell_feature_compute.py`（单通道版）、`single_cell_extract.py` —— 被双通道版 `cell_feature_compute_two_channels.py` 取代。

### 5. 未用于主流程的预处理子类
- `image_preprocessing/` 下 `bandpass_filter.py`、`gamma_transform.py`、`gaussian_filter.py`、`background_remove_and_auto_contrast.py`、`ostu_threshold.py`、`SRH_to_HE.py` —— 前处理编排类 `Image_Preprocessing_Utils` 实际只调用了 `txt2image`、`image_32bit_to_8bit`、`contrast_stretch`、`substracts_backgroud` 四个子类，其余为未启用的可选滤波/伪染色工具。

### 6. 工程/IDE 配置文件
- `.github/`、`.idea/`、`__pycache__/`、`.gitignore`、`.gitattributes`、`.pre-commit-config.yaml` 等。

### 7. 敏感信息（已清除，而非仅排除文件）
- 所有硬编码绝对路径（`C:/Users/baron/Desktop/...`、`C:/Users/dell/Desktop/LJL/BC article/...`、`D:/research/...`）→ 替换为相对路径 `./data`、`./yolov5` 等；
- Roboflow 数据集 `workspace`（`frinfox`）、项目 URL 等账号/命名信息 → 从 `data.yaml` 中移除，仅保留说明；
- wandb 训练日志中的账户/机器名（如 `Lenovo`）→ 连同 `wandb/` 目录一并删除。

---

## 四、敏感信息清理清单

| 位置 | 原内容 | 处理方式 |
|---|---|---|
| 各 `.py` 的 `__main__`/debug 段 | `C:/Users/baron/Desktop/...`、`C:/Users/dell/Desktop/LJL/BC article/final_80cases_data_LJL`、`D:/research/biomedical_optics/...` 等 | 替换为 `./data`、`./yolov5` 等相对占位 |
| `yolov5/data/spheroids/data.yaml` | `workspace: frinfox`、`project: bladder-cancer-lipid-droplet`、roboflow URL | 删除，替换为文字说明 |
| `yolov5/wandb/` | 训练日志（含机器名 `Lenovo`、时间戳、账号元数据） | 整目录删除 |
| `yolov5/note.txt` | 训练命令备忘（含 `--device 0` 等） | 删除（训练范围外） |

---

## 五、复现提示（重要）

- **LD 特征生成的中间脚本缺失**：原始代码中 `classification/merge_feature.py` 读取 `*yolo_LD_feature.csv`（由 YOLO 检测结果 + 细胞 mask 计算出的 5 个 LD 特征），但该 CSV 的**生成脚本未在原始代码库中找到**（推测为作者本地未纳入版本控制的内联脚本）。本仓库已保留 YOLOv5 检测链路（`yolov5/detect.py`）与特征合并脚本（`merge_feature.py`），读者可据此自行补全「检测框 → 逐细胞 LD 特征」这一小步；其余 15 个特征（形态 + 脂质/蛋白组成）由 `cell_feature_compute_two_channels.py` 完整计算。
- **模型命名**：分割权重文件名为 `cell_pose_deep_multiscale_v2_checkpoint_final.pt`，推理脚本 `test_one_image.py` 通过 `model_name + "_checkpoint_final.pt"` 加载，故 `model_name` 应为 `cell_pose_deep_multiscale_v2`。
- **运行环境**：`substracts_backgroud.py` 依赖第三方 `cv2-rolling-ball`（默认 `substracts_background_flag=False`，未启用）。
