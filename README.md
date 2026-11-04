# LUCID — Lipid-featured Urine Cytology with Intelligent Detection

本仓库是论文 **《LUCID: Lipid-featured Urine Cytology with Intelligent Detection for Non-Invasive Early Diagnosis of Bladder Cancer》**（投稿 *Cell Reports Physical Science*）的**模型推理与应用验证**阶段代码，供期刊 online 发布与论文方法复现使用。

LUCID 是一个无标记的分子细胞学框架：通过对尿液脱落细胞（UECs）进行双色受激拉曼散射（SRS）成像，结合可解释人工智能，实现膀胱癌（BCa）的非侵入性早期诊断。整个流程为：

> 尿液前处理 → 双色 SRS 成像 → 矩阵解混（脂质/蛋白）→ **DS-Cellpose 单细胞分割** → **YOLOv5 脂滴（LD）检测** → **20 维单细胞特征提取** → **PCA 降维 + MIL-XGBoosting 分类**

> ⚠️ 本仓库**仅包含「模型推理 + 应用验证」阶段的代码**（即上述粗体加粗的三个机器学习模块及其上下游特征处理）。样本采集、SRS 成像的硬件控制程序（LabVIEW）与 MATLAB 拼接脚本为专有/另行提供，未包含在此；深度学习模型的**训练**代码同样不在本仓库范围（仅保留推理所需的最小模型定义与权重）。

---

## 目录结构

```
LUCID_release/
├── README.md                     # 本文件
├── CODE_SELECTION_NOTES.md       # 代码整理思路与保留/排除依据
├── requirements.txt              # Python 依赖
├── run_inference.py              # 【新增】统一推理/验证入口脚本
│
├── segmentation/                 # DS-Cellpose 单细胞分割（推理）
│   ├── model_deep_multiscale.py  #    DS-Cellpose 网络定义（CPnet_deep_multiscale）
│   ├── test_one_image.py         #    单文件夹图像推理类 Test_One_Image
│   ├── utils/utils.py            #    mask 后处理（generate_mask 等）
│   └── checkpoint/               #    训练好的分割模型权重（.pt）
│
├── yolov5/                       # YOLOv5 脂滴检测（推理，官方实现精简版）
│   ├── detect.py                 #    批量推理入口
│   ├── best.pt                   #    训练好的 LD 检测权重
│   ├── models/  utils/           #    YOLOv5 核心模块
│   └── data/spheroids/           #    LD 检测数据集配置 + 示例图像
│
├── feature_extraction/           # 图像前处理 + 单细胞特征提取
│   ├── image_preprocessing_utils.py    # 前处理编排（txt→8bit jpg）
│   ├── image_postprocessing_utils.py   # 特征提取编排（mask→20维特征）
│   ├── image_preprocessing/      #    前处理子类（对比度拉伸、格式转换等）
│   └── image_postprocessing/     #    特征计算子类（形态/核/脂滴/比例/成像特征）
│
├── classification/               # PCA + MIL-XGBoosting 分类与验证
│   ├── PCAmil_PCAonallpatients.py   # PCA 降维（IncrementalPCA, 10 主成分）
│   ├── mil-with_InitLabel.py        # MIL-XGBoosting 训练/预测 + 留一交叉验证
│   ├── merge_feature.py             # 合并形态/组成/LD 特征
│   ├── get_marker_cell_num.py       # 标记细胞统计（max 池化患者级概率）
│   ├── get_marker_cell_feature.py   # 标记细胞特征分析
│   ├── marker_cell_counter.py       # 标记细胞定位与计数
│   ├── merge_clf_result.py          # 汇总各特征组合的分类指标
│   └── single_cell_roc.py           # 单细胞/患者级 ROC 与 Youden 阈值
│
└── data/                         # 【示例】输入/输出数据目录（占位，见下）
```

---

## 环境安装

```bash
pip install -r requirements.txt
```

- 分割与 LD 检测若需 GPU 加速，请安装对应 CUDA 版本的 PyTorch。
- `cv2-rolling-ball` 用于 `image_preprocessing/substracts_backgroud.py` 中的背景去除（默认不启用）。

---

## 运行步骤

### 0. 准备数据

约定数据目录结构（与原文一致）：

```
data/
├── negative/                 # 非 BCa（54 例）
│   └── <case_name>/
│       ├── <img> P 791.8nm *.txt        # 蛋白通道 SRS 图像（文本格式）
│       ├── <img> L 796.8nm *.txt        # 脂质通道 SRS 图像（文本格式）
│       └── tile_640_yolo/               # 切分到 640×640 的 LD 检测子图
└── positive/                 # BCa（26 例）
    └── ...
```

> 图像命名约定沿用原始代码：蛋白通道含 `" P 791.8nm "`，脂质通道含 `" L 796.8nm "`（对应论文 2930 cm⁻¹ 与 2850 cm⁻¹ 两个 Raman 波段）。

### 1. 图像前处理 + 单细胞分割 + 特征提取（一键）

```bash
python run_inference.py --data_dir ./data --mode all
# 或分步执行：
python run_inference.py --data_dir ./data --mode preprocess   # 仅前处理
python run_inference.py --data_dir ./data --mode segment      # 仅分割（可加 --cuda）
python run_inference.py --data_dir ./data --mode feature      # 仅特征提取
python run_inference.py --data_dir ./data --mode ld           # 仅 YOLOv5 脂滴检测
```

各步骤内部调用的是**原始核心类**（`Image_Preprocessing_Utils`、`Test_One_Image`、`Image_Postprocessing_Utils`、YOLOv5 `detect.py`），未改动其函数逻辑。

### 2. 脂滴（LD）检测

```bash
# 直接调用 YOLOv5（run_inference.py --mode ld 内部即执行此命令）
python yolov5/detect.py \
    --weights yolov5/best.pt \
    --source <case>/tile_640_yolo \
    --project <case>/tile_640_yolo --name det \
    --save-txt --save-conf --line-thickness 1 --hide-labels --hide-conf
```

检测结果（bounding box + confidence）以 `.txt` 标签保存，用于后续 LD 特征（LD 数量、LD 面积、LD 面积占比、LD 距离、LD 相对距离）的计算。

### 3. PCA 降维

```bash
cd classification
python PCAmil_PCAonallpatients.py
```

该脚本按论文设定对选定特征组合做 `IncrementalPCA(n_components=10)`，输出 `*_feat_PCAwithPositive_mil.xlsx`（以及 `original_*.xlsx` 原始特征、`coef_pca_*.xlsx` 主成分载荷）。特征组合（`dict_`）对应论文图 4 的消融实验：
`all` / `LD` / `morph` / `comp` / `morph+LD` / `comp-LD` / `all-LD`。

### 4. MIL-XGBoosting 分类与留一交叉验证

```bash
cd classification
python mil-with_InitLabel.py
```

实现论文 Methods 中的 MIL-XGBoosting：
- 每个患者为一个 bag，细胞内实例特征为 10 个主成分；
- `XGBClassifier(n_estimators=200, learning_rate=0.04, max_depth=10, objective='binary:logistic')`；
- top-k（k=5）策略对误分正包重新标注，迭代直至收敛；
- 患者级概率 = 该患者所有细胞预测概率的**最大值**（max pooling）；
- 患者级留一交叉验证，输出 sensitivity / specificity / accuracy / AUC 与 ROC 曲线。

### 5. 应用验证（标记细胞分析与 ROC）

```bash
cd classification
python get_marker_cell_num.py        # 标记细胞数量与患者级 max 概率
python get_marker_cell_feature.py    # 标记细胞 vs 非标记细胞特征对比
python marker_cell_counter.py        # 标记细胞定位与可视化
python merge_clf_result.py           # 汇总各特征组合分类指标
python single_cell_roc.py            # ROC 曲线与 Youden 最优阈值
```

---

## 各模块功能说明

### segmentation（DS-Cellpose 分割）
- `model_deep_multiscale.py`：DS-Cellpose 网络，在 Cellpose 架构的解码器中引入**深度监督（DS）分支**与多尺度融合（`deep_upsample3/2` + `fuse_out`），用于克服 UEC 尺寸/形态差异大的分割难题。
- `test_one_image.py`：`Test_One_Image` 类，加载 `checkpoint/*_checkpoint_final.pt` 权重，对蛋白通道图像（`* P 791.8nm *image.jpg`）推理，输出逐细胞实例分割 mask（`result.png` 及可视化 `result_overlay.png`）。

### yolov5（脂滴检测）
- 基于 Ultralytics YOLOv5，检测脂质通道中高亮的小斑点（脂滴）。权重 `best.pt` 由约 150 张 2850 cm⁻¹ SRS 图像人工标注训练得到（详见论文 Methods）。

### feature_extraction（特征提取）
- `image_preprocessing_utils.py`：txt → 32bit→8bit 图像 →（可选）对比度拉伸 / 背景去除。
- `image_postprocessing_utils.py`：加载分割 mask + 双通道图像，调用 `cell_feature_compute_two_channels.py` 计算 **20 维单细胞特征**：
  - 形态特征（10）：面积、离心率、等效直径、长轴、短轴、周长、形状、核面积、细胞质面积、核质比；
  - 组成特征（10）：脂质强度、蛋白强度、脂蛋白比、细胞质内脂质/蛋白强度、以及 5 个 LD 相关特征。

### classification（PCA + MIL-XGBoosting）
- 见上文「运行步骤 3–5」。

---

## 示例用法

1. **端到端推理一个病例**：
   ```bash
   python run_inference.py --data_dir ./data --mode all --cuda
   ```
2. **仅跑分类验证**（假设特征已完成）：
   ```bash
   cd classification && python PCAmil_PCAonallpatients.py && python mil-with_InitLabel.py
   ```
3. **LD 检测单张图**：
   ```bash
   python yolov5/detect.py --weights yolov5/best.pt --source <img>.jpg --save-txt --save-conf
   ```

---

## 数据与模型权重说明

- 临床数据（80 例尿液样本的 SRS 图像与单细胞特征）因涉及患者隐私，未随代码公开，可通过合理请求向通讯作者获取（见论文 Data availability）。
- 分割权重 `segmentation/checkpoint/*.pt` 与 LD 检测权重 `yolov5/best.pt` 已随仓库提供，可直接用于推理复现。
- `yolov5/data/spheroids/` 内含 LD 检测的示例测试图像，可用于快速验证检测流程。

---

## 许可证与致谢

- YOLOv5 部分沿用其原始 GPL-3.0 许可证（见 `yolov5/LICENSE`）。
- DS-Cellpose 原始实现见 https://github.com/jormehao-cyber/DS-Cellpose.git 。
- 论文方法细节请参阅正式发表的正文与补充材料。
