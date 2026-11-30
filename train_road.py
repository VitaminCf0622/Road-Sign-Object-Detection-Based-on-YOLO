"""
道路标签识别 - 训练脚本.

运行前请确认：
1. 已运行 convert_labelme_to_yolo.py 生成 data/road_sign/road_sign.yaml
2. 已安装 yolov5-master 的依赖: pip install -r requirements.txt

用法：
    python train_road.py                        # 默认参数训练
    python train_road.py --epochs 200 --batch 16  # 自定义参数
    python train_road.py --resume runs/train/exp  # 断点续训
"""

import sys
from pathlib import Path

# 确保 yolov5-master 在 sys.path 中
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# 导入解析参数的函数 + main
from train import main, parse_opt

if __name__ == "__main__":
    args_list = [
        "--data",
        str(ROOT / "data" / "road_sign" / "road_sign.yaml"),
        "--weights",
        "yolov5s.pt",
        "--epochs",
        "200",
        "--batch-size",
        "16",
        "--imgsz",
        "640",
        "--freeze",
        "0",
        "--project",
        "runs/train",
        "--name",
        "road_sign",
    ]
    # 组装命令行参数
    sys.argv = [sys.argv[0], *args_list, *sys.argv[1:]]
    # 重点：先解析得到opt，再传给main
    opt = parse_opt()
    main(opt)
