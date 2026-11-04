# -*- coding: utf-8 -*-
"""
LUCID —— 推理与应用验证入口脚本
================================

本脚本是论文《LUCID: Lipid-featured Urine Cytology with Intelligent Detection ...》中
模型推理与应用验证阶段的统一入口。它依次调用以下核心模块（均保留原函数写法）：

  1. 图像前处理     feature_extraction/image_preprocessing_utils.py  (Image_Preprocessing_Utils)
  2. 单细胞分割     segmentation/test_one_image.py                   (Test_One_Image, DS-Cellpose)
  3. 单细胞特征提取 feature_extraction/image_postprocessing_utils.py (Image_Postprocessing_Utils)
  4. 脂滴(LD)检测   yolov5/detect.py                                  (YOLOv5)
  5. PCA + MIL-XGBoosting 分类  classification/PCAmil_PCAonallpatients.py + mil-with_InitLabel.py

说明：
  - 本脚本只负责“编排”，不改动任何核心函数逻辑；
  - 所有输入/输出路径均为相对路径（./data/...），可复现；
  - 各步骤也可独立运行（见 README.md）。

用法：
  python run_inference.py --data_dir ./data --mode segment   # 仅分割
  python run_inference.py --data_dir ./data --mode feature   # 分割+特征提取
  python run_inference.py --data_dir ./data --mode all       # 完整流程（不含分类）
"""
import os
import sys
import argparse
import glob

# 将各模块目录加入 sys.path，保证原代码内的相对 import 可正常工作
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "feature_extraction"))
sys.path.insert(0, os.path.join(BASE_DIR, "segmentation"))
sys.path.insert(0, os.path.join(BASE_DIR, "classification"))


def run_preprocessing(data_dir):
    """步骤 1：图像前处理（txt -> 8bit jpg，可选对比度拉伸/背景去除）"""
    from image_preprocessing_utils import Image_Preprocessing_Utils
    pre = Image_Preprocessing_Utils(
        debug=False,
        contrast_stretch_flag=False,
        substracts_background_flag=False,
    )
    # 约定目录结构：data_dir/{negative,positive}/case/*.txt
    for pn in ("negative", "positive"):
        pn_dir = os.path.join(data_dir, pn)
        for case_dir in glob.glob(os.path.join(pn_dir, "*")):
            if not os.path.isdir(case_dir):
                continue
            for txt in glob.glob(os.path.join(case_dir, "* P 791.8nm *.txt")):
                image = pre(txt)
                import cv2
                cv2.imwrite(txt.rsplit(".txt", 1)[0] + " image.jpg", image)


def run_segmentation(data_dir, model_name="cell_pose_deep_multiscale_v2",
                     model_path="./segmentation/checkpoint", cuda=False):
    """步骤 2：DS-Cellpose 单细胞分割（蛋白通道图像 -> 分割 mask）"""
    from test_one_image import Test_One_Image
    infer = Test_One_Image(
        model_name=model_name,
        model_path=model_path,
        cuda_flag=cuda,
        new_size=(400, 400),
    )
    for pn in ("negative", "positive"):
        pn_dir = os.path.join(data_dir, pn)
        for case_dir in glob.glob(os.path.join(pn_dir, "*")):
            if os.path.isdir(case_dir):
                infer(case_dir)


def run_feature_extraction(data_dir):
    """步骤 3：单细胞特征提取（分割 mask + 双通道 SRS 图像 -> 单细胞 20 维特征 CSV）"""
    from image_postprocessing_utils import Image_Postprocessing_Utils
    post = Image_Postprocessing_Utils(
        hole_filling_kernel_size=5,
        cell_split_min_distance=12,
        cell_split_kernel=11,
        cell_feature_compute_percentage_lipid=0.2,
    )
    for pn in ("negative", "positive"):
        pn_dir = os.path.join(data_dir, pn)
        for case_dir in glob.glob(os.path.join(pn_dir, "*")):
            if not os.path.isdir(case_dir):
                continue
            for image_p in glob.glob(os.path.join(case_dir, "* P 791.8nm *.txt")):
                mask_path = image_p.replace(".txt", " result.png")
                csv_save_path = image_p.replace(".txt", ".csv")
                if not os.path.exists(mask_path):
                    continue
                post(image_p_path=image_p, mask_path=mask_path, csv_save_path=csv_save_path)


def run_ld_detection(data_dir, weights="./yolov5/best.pt", device=""):
    """步骤 4：YOLOv5 脂滴检测（对 640 tile 图像做批量推理，保存 txt 标签）"""
    import subprocess
    detect_py = os.path.join(BASE_DIR, "yolov5", "detect.py")
    # 约定：待检测图像已按论文方法切分为 2x2 tile 并 resize 到 640x640，
    # 存放于每个 case 目录下的 tile_640_yolo 子目录。
    for pn in ("negative", "positive"):
        pn_dir = os.path.join(data_dir, pn)
        for case_dir in glob.glob(os.path.join(pn_dir, "*")):
            src = os.path.join(case_dir, "tile_640_yolo")
            if not os.path.isdir(src):
                continue
            cmd = [
                sys.executable, detect_py,
                "--weights", weights,
                "--source", src,
                "--project", src,
                "--name", "det",
                "--save-txt", "--save-conf",
                "--line-thickness", "1",
                "--hide-labels", "--hide-conf",
                "--device", device or "cpu",
            ]
            print(" ".join(cmd))
            subprocess.run(cmd, cwd=os.path.dirname(detect_py), check=True)


def main():
    parser = argparse.ArgumentParser(description="LUCID 推理与应用验证统一入口")
    parser.add_argument("--data_dir", default="./data", help="数据根目录（含 negative/positive 子目录）")
    parser.add_argument("--mode", default="all", choices=["preprocess", "segment", "feature", "ld", "all"],
                        help="运行阶段：preprocess / segment / feature / ld / all")
    parser.add_argument("--cuda", action="store_true", help="分割阶段是否使用 CUDA")
    args = parser.parse_args()

    if args.mode in ("preprocess", "all"):
        print("[1/4] 图像前处理 ...")
        run_preprocessing(args.data_dir)
    if args.mode in ("segment", "all"):
        print("[2/4] DS-Cellpose 单细胞分割 ...")
        run_segmentation(args.data_dir, cuda=args.cuda)
    if args.mode in ("feature", "all"):
        print("[3/4] 单细胞特征提取 ...")
        run_feature_extraction(args.data_dir)
    if args.mode in ("ld", "all"):
        print("[4/4] YOLOv5 脂滴检测 ...")
        run_ld_detection(args.data_dir)
    print("完成。后续请按 README.md 运行 PCA 与 MIL-XGBoosting 分类。")


if __name__ == "__main__":
    main()
