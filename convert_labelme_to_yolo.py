# -*- coding: utf-8 -*-
from __future__ import annotations

"""
将 LabelMe 格式的道路标签 JSON 转换为 YOLOv5 格式的数据集。

功能：
1. 读取 LabelMe JSON（rectangle 标注）
2. 处理同义类别合并（纵向裂缝 → 纵向裂纹）
3. 取 points 坐标的 min/max 确保左上角在第一个点
4. 归一化为 YOLO 格式（class cx cy w h）
5. 按比例划分 train / val / test
6. 生成 data.yaml 配置文件

用法：
    python convert_labelme_to_yolo.py ^
        --input "data/道路标签（新）" ^
        --output "data/road_sign" ^
        --train 0.8 --val 0.1 --test 0.1
"""

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path


# 类别映射：原始标签 → 统一后的类别名
# 纵向裂缝 合并到 纵向裂纹
LABEL_MERGE = {
    "纵向裂缝": "纵向裂纹",
}

# 最终类别列表（按字母排序确保确定性）
CLASS_NAMES = [
    "坑槽",
    "松散",
    "护栏损坏",
    "方形雨水盖",
    "块状修补",
    "抛洒物",
    "横向修补",
    "横向裂纹",
    "锥形桶",
    "网状修补",
    "网状裂纹",
    "圆形井盖",
    "圆形桶",
    "圆形雨水盖",
    "标线模糊",
    "纵向修补",
    "纵向裂纹",
    "人",
]

# 建立 label → class_id 映射
LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def convert_json_to_yolo_txt(json_path: Path) -> tuple[str | None, list[str]]:
    """
    将单个 LabelMe JSON 转换为 YOLO txt 行列表。

    Returns:
        (图片文件名, YOLO 标注行列表)。如果 JSON 无有效标注则返回 (stem, [])。
        如果 JSON 找不到对应图片则返回 (None, [])。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_w = data.get("imageWidth")
    img_h = data.get("imageHeight")
    if not img_w or not img_h:
        print(f"  [跳过] {json_path.name}: 缺少 imageWidth/imageHeight")
        return None, []

    lines = []
    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "rectangle":
            continue
        label = shape.get("label", "").strip()
        # 同义合并
        label = LABEL_MERGE.get(label, label)

        if label not in LABEL_TO_ID:
            print(f"  [未知标签] {json_path.name}: '{label}'")
            continue

        class_id = LABEL_TO_ID[label]
        points = shape["points"]
        if len(points) < 2:
            continue

        # 取 min/max 确保顺序正确（points 可能是 [右下, 左上]）
        (x1, y1), (x2, y2) = points[0], points[1]
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)

        # 归一化
        cx = (x_min + x_max) / 2.0 / img_w
        cy = (y_min + y_max) / 2.0 / img_h
        w = (x_max - x_min) / img_w
        h = (y_max - y_min) / img_h

        # 边界保护
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    stem = json_path.stem
    return stem, lines


def find_image(input_dir: Path, stem: str) -> Path | None:
    """在输入目录下查找同名图片（支持 jpg/jpeg/png）。"""
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        p = input_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def write_yaml(output_path: Path, train_ratio: float, val_ratio: float, test_ratio: float):
    """生成 YOLOv5 格式的 data.yaml。"""
    nc = len(CLASS_NAMES)
    names_str = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    yaml_content = f"""# 道路病害与设施检测数据集
# 由 convert_labelme_to_yolo.py 自动生成
path: .
train: train/images
val: val/images
test: test/images

nc: {nc}
names:
{names_str}
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"\n✓ 已生成配置文件: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="LabelMe JSON → YOLOv5 数据集")
    parser.add_argument("--input", required=True, help="LabelMe JSON + 图片所在目录")
    parser.add_argument("--output", required=True, help="输出数据集目录")
    parser.add_argument("--train", type=float, default=0.8, help="训练集比例 (默认 0.8)")
    parser.add_argument("--val", type=float, default=0.1, help="验证集比例 (默认 0.1)")
    parser.add_argument("--test", type=float, default=0.1, help="测试集比例 (默认 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认 42)")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出目录")
    args = parser.parse_args()

    random.seed(args.seed)

    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()

    # 校验比例
    s = args.train + args.val + args.test
    if abs(s - 1.0) > 1e-6:
        print(f"[错误] train+val+test = {s}, 必须等于 1.0")
        return

    if not input_dir.exists():
        print(f"[错误] 输入目录不存在: {input_dir}")
        return

    if output_dir.exists():
        if args.overwrite:
            shutil.rmtree(output_dir)
        else:
            print(f"[错误] 输出目录已存在: {output_dir} (加 --overwrite 覆盖)")
            return

    # 0. 创建目录结构
    for split in ("train", "val", "test"):
        (output_dir / split / "images").mkdir(parents=True)
        (output_dir / split / "labels").mkdir(parents=True)

    # 1. 收集所有 JSON 文件
    json_files = sorted(input_dir.glob("*.json"))
    print(f"\n=== LabelMe → YOLOv5 转换开始 ===")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"JSON 文件数: {len(json_files)}")
    print(f"类别数: {len(CLASS_NAMES)}")
    print(f"类别: {CLASS_NAMES}")
    print()

    # 2. 转换 + 收集有效样本
    samples: list[tuple[Path, list[str]]] = []  # (image_path, yolo_lines)
    skipped_no_img = 0
    skipped_no_label = 0
    stats = Counter()

    for i, jf in enumerate(json_files, 1):
        stem, lines = convert_json_to_yolo_txt(jf)
        if stem is None:
            skipped_no_img += 1
            continue

        img_path = find_image(input_dir, stem)
        if img_path is None:
            print(f"  [无图片] {jf.stem}")
            skipped_no_img += 1
            continue

        # 统计
        for line in lines:
            cid = int(line.split()[0])
            stats[CLASS_NAMES[cid]] += 1

        samples.append((img_path, lines))
        if i % 500 == 0:
            print(f"  已处理 {i}/{len(json_files)} ...")

    print(f"\n转换完成:")
    print(f"  有效样本: {len(samples)}")
    print(f"  跳过（无图片/无有效标注）: {skipped_no_img + skipped_no_label}")
    print(f"\n各类别标注数统计:")
    for name, cnt in stats.most_common():
        print(f"  {name}: {cnt}")

    # 3. 打乱并划分
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    splits = {
        "train": samples[:n_train],
        "val": samples[n_train : n_train + n_val],
        "test": samples[n_train + n_val :],
    }

    print(f"\n数据集划分:")
    print(f"  train: {len(splits['train'])}")
    print(f"  val:   {len(splits['val'])}")
    print(f"  test:  {len(splits['test'])}")

    # 4. 写入文件
    for split_name, split_samples in splits.items():
        img_dir = output_dir / split_name / "images"
        lbl_dir = output_dir / split_name / "labels"

        for img_path, lines in split_samples:
            # 复制图片
            dst_img = img_dir / img_path.name
            shutil.copy2(img_path, dst_img)
            # 写 YOLO txt
            dst_txt = lbl_dir / f"{img_path.stem}.txt"
            with open(dst_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
                if lines:
                    f.write("\n")

        print(f"  ✓ {split_name}: 写入 {len(split_samples)} 张图片 + 标签")

    # 5. 生成 data.yaml
    write_yaml(output_dir / "road_sign.yaml", args.train, args.val, args.test)

    print(f"\n=== 转换完成 ===")
    print(f"使用方法:")
    print(f"  训练: python train.py --data {output_dir / 'road_sign.yaml'} --weights yolov5s.pt")
    print(f"  检测: python detect.py --data {output_dir / 'road_sign.yaml'} --weights runs/train/exp/weights/best.pt")


if __name__ == "__main__":
    main()
