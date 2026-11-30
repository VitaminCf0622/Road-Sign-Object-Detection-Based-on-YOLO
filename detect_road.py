# -*- coding: utf-8 -*-
"""
道路标签识别 - 检测/推理脚本

用法：
    python detect_road.py                                          # 默认检测测试集
    python detect_road.py --source data/road_sign/test/images      # 指定图片/目录
    python detect_road.py --source video.mp4                       # 视频
    python detect_road.py --source 0                               # 摄像头
"""

import sys
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from detect import run

# 默认指向道路标签数据集的配置和权重
# 如果命令行传了参数，会被 argparse 覆盖
run(
    weights="runs/train/road_sign3/weights/best.pt",
    source=str(ROOT / "data" / "road_sign" / "test" / "images"),
    data=str(ROOT / "data" / "road_sign" / "road_sign.yaml"),
    conf_thres=0.25,
    iou_thres=0.45,
    project="runs/detect",
    name="road_sign",
)
