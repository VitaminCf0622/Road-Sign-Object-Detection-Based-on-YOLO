# -*- coding: utf-8 -*-
"""
道路标签识别系统 - PyQt5 图形界面

功能：
- 加载训练好的 YOLOv5 权重（自动查找 runs/train/*/weights/best.pt）
- 支持图片、视频、摄像头三种输入
- 可调置信度 / IoU 阈值
- 显示检测框、中文类别名与置信度，右侧实时统计各类别数量
- 保存检测结果图片

用法：
    python road_sign_gui.py
"""

import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

FILE = Path(__file__).resolve()
ROOT = FILE.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.experimental import attempt_load
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes

# 英文类名 → 中文显示名
NAME_ZH = {
    "pit": "坑槽",
    "loose": "松散",
    "guardrail_damage": "护栏损坏",
    "square_drain": "方形雨水盖",
    "patch_block": "块状修补",
    "spill": "抛洒物",
    "patch_transverse": "横向修补",
    "crack_transverse": "横向裂纹",
    "traffic_cone": "锥形桶",
    "patch_net": "网状修补",
    "crack_net": "网状裂纹",
    "round_manhole": "圆形井盖",
    "round_barrel": "圆形桶",
    "round_drain": "圆形雨水盖",
    "marking_obscure": "标线模糊",
    "patch_longitudinal": "纵向修补",
    "crack_longitudinal": "纵向裂纹",
    "person": "人",
}

SUPPORTED_IMAGE = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMGSZ = 640


def find_weights():
    """查找训练产出的 best.pt，优先取最新。"""
    candidates = sorted(
        (ROOT / "runs" / "train").glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return str(candidates[0]) if candidates else None


def get_font(size):
    """加载支持中文的字体。"""
    for p in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


class RoadDetector:
    """YOLOv5 推理封装（letterbox → NMS → 中文标注绘制）。"""

    def __init__(self, weights, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = attempt_load(weights, device=self.device)
        self.stride = int(self.model.stride.max())
        self.names = self.model.names  # dict: id -> 英文类名
        self.colors = {}
        for i, name in self.names.items():
            hue = int(180 * i / max(1, len(self.names)))
            hsv = np.uint8([[[hue, 220, 230]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            self.colors[i] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    @torch.no_grad()
    def infer(self, frame, conf_thres=0.25, iou_thres=0.45):
        """
        对 BGR 图像推理。

        Returns:
            (标注后的 BGR 图像, 检测结果列表 [(cls_id, 中文名, 置信度, (x1,y1,x2,y2))])
        """
        img, ratio, pad = letterbox(frame, (IMGSZ, IMGSZ), stride=self.stride, auto=True)
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR → RGB, HWC → CHW
        img = np.ascontiguousarray(img)
        tensor = torch.from_numpy(img).to(self.device).float() / 255.0
        tensor = tensor.unsqueeze(0)

        pred = self.model(tensor)[0]
        dets = non_max_suppression(pred, conf_thres, iou_thres, max_det=300)[0]

        results = []
        if dets is not None and len(dets):
            dets[:, :4] = scale_boxes(tensor.shape[2:], dets[:, :4], frame.shape).round()
            for *xyxy, conf, cls in dets.tolist():
                cls_id = int(cls)
                name = self.names.get(cls_id, str(cls_id))
                results.append((cls_id, NAME_ZH.get(name, name), float(conf), tuple(int(v) for v in xyxy)))

        return self.draw(frame, results), results

    def draw(self, frame, results):
        """用 PIL 在图像上绘制检测框和中文标签。"""
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        font_size = max(14, int(img.width / 70))
        font = get_font(font_size)

        for cls_id, name_zh, conf, (x1, y1, x2, y2) in results:
            color = self.colors.get(cls_id, (0, 255, 0))
            rgb = (color[2], color[1], color[0])
            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=max(2, img.width // 400))

            text = f"{name_zh} {conf:.2f}"
            try:
                l, t, r, b = draw.textbbox((0, 0), text, font=font)
                tw, th = r - l, b - t
            except AttributeError:  # 旧版 Pillow
                tw, th = draw.textsize(text, font=font)
                t = 0
            ty = max(0, y1 - th - t - 6)
            draw.rectangle([x1, ty, x1 + tw + 8, ty + th + t + 6], fill=rgb)
            draw.text((x1 + 4, ty + 3 - t), text, fill=(255, 255, 255), font=font)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


class MainWindow(QMainWindow):
    def __init__(self, weights):
        super().__init__()
        self.setWindowTitle("道路标签识别系统 - YOLOv5")
        self.resize(1180, 760)

        self.detector = None
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer)
        self.current_frame = None   # 当前原始帧 (BGR)
        self.annotated = None       # 当前标注帧 (BGR)
        self.current_image = None   # 用于 QLabel 自适应缩放

        self._build_ui(weights)
        self._load_model(weights)

    # ---------------- UI ----------------
    def _build_ui(self, weights):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # 第一行：按钮
        bar = QHBoxLayout()
        self.btn_img = QPushButton("打开图片")
        self.btn_video = QPushButton("打开视频")
        self.btn_cam = QPushButton("打开摄像头")
        self.btn_stop = QPushButton("停止")
        self.btn_save = QPushButton("保存结果")
        self.btn_stop.setEnabled(False)
        for b in (self.btn_img, self.btn_video, self.btn_cam, self.btn_stop, self.btn_save):
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)

        self.btn_img.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_cam.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_stream)
        self.btn_save.clicked.connect(self.save_result)

        # 第二行：阈值滑块
        sliders = QHBoxLayout()
        sliders.addWidget(QLabel("置信度"))
        self.sl_conf = QSlider(Qt.Horizontal)
        self.sl_conf.setRange(5, 95)
        self.sl_conf.setValue(25)
        self.lb_conf = QLabel("0.25")
        self.lb_conf.setFixedWidth(45)
        sliders.addWidget(self.sl_conf, 1)
        sliders.addWidget(self.lb_conf)

        sliders.addSpacing(24)
        sliders.addWidget(QLabel("IoU"))
        self.sl_iou = QSlider(Qt.Horizontal)
        self.sl_iou.setRange(10, 90)
        self.sl_iou.setValue(45)
        self.lb_iou = QLabel("0.45")
        self.lb_iou.setFixedWidth(45)
        sliders.addWidget(self.sl_iou, 1)
        sliders.addWidget(self.lb_iou)
        root.addLayout(sliders)

        self.sl_conf.valueChanged.connect(lambda v: self.lb_conf.setText(f"{v / 100:.2f}"))
        self.sl_iou.valueChanged.connect(lambda v: self.lb_iou.setText(f"{v / 100:.2f}"))

        # 内容区：图像 + 统计
        content = QHBoxLayout()
        self.view = QLabel("请打开图片、视频或摄像头")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(760, 520)
        self.view.setStyleSheet("background-color:#1e1e1e;color:#cccccc;border:1px solid #444;")
        content.addWidget(self.view, 1)

        panel = QVBoxLayout()
        panel.addWidget(QLabel("检测统计"))
        self.list_stats = QListWidget()
        self.list_stats.setFixedWidth(260)
        panel.addWidget(self.list_stats)
        self.lb_summary = QLabel("检测目标: 0")
        panel.addWidget(self.lb_summary)
        content.addLayout(panel)
        root.addLayout(content, 1)

        self.statusBar().showMessage(f"权重: {weights}")

    def _load_model(self, weights):
        try:
            self.detector = RoadDetector(weights)
            self.statusBar().showMessage(
                f"模型已加载 | 类别 {len(self.detector.names)} | 设备 {self.detector.device} | {weights}"
            )
        except Exception as e:  # 模型缺失或损坏时给出提示
            QMessageBox.critical(self, "模型加载失败", f"{e}\n\n请先完成训练，生成 weights/best.pt")
            self.detector = None

    # ---------------- 推理 ----------------
    def _run_detect(self, frame):
        if self.detector is None:
            return
        conf = self.sl_conf.value() / 100.0
        iou = self.sl_iou.value() / 100.0
        annotated, results = self.detector.infer(frame, conf, iou)
        self.annotated = annotated
        self._show(annotated)
        self._update_stats(results)

    def _show(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.current_image = QPixmap.fromImage(qimg)
        self._fit_view()

    def _fit_view(self):
        if self.current_image is None:
            return
        self.view.setPixmap(
            self.current_image.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def _update_stats(self, results):
        self.list_stats.clear()
        counter = Counter(name for _, name, _, _ in results)
        for name, cnt in counter.most_common():
            self.list_stats.addItem(f"{name}  ×{cnt}")
        self.lb_summary.setText(f"检测目标: {len(results)}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_view()

    # ---------------- 输入源 ----------------
    def open_image(self):
        self.stop_stream()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(ROOT / "data" / "road_sign" / "test" / "images"),
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp);;所有文件 (*)"
        )
        if not path:
            return
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)  # 兼容中文路径
        if frame is None:
            QMessageBox.warning(self, "读取失败", f"无法读取图片:\n{path}")
            return
        self.current_frame = frame
        self._run_detect(frame)
        self.statusBar().showMessage(f"图片: {path}")

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", str(ROOT), "视频 (*.mp4 *.avi *.mkv *.mov);;所有文件 (*)"
        )
        if not path:
            return
        self._start_stream(path, is_camera=False)

    def open_camera(self):
        self._start_stream(0, is_camera=True)

    def _start_stream(self, source, is_camera):
        self.stop_stream()
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            QMessageBox.warning(self, "打开失败", f"无法打开输入源: {source}")
            return
        self.cap = cap
        self.btn_stop.setEnabled(True)
        self.btn_img.setEnabled(False)
        self.btn_video.setEnabled(False)
        self.btn_cam.setEnabled(False)
        self.timer.start(30)  # ~33 FPS，推理较慢时自动降速
        self.statusBar().showMessage("摄像头已开启，正在检测..." if is_camera else f"视频: {source}")

    def _on_timer(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop_stream()
            self.statusBar().showMessage("输入源已结束")
            return
        self.current_frame = frame
        self._run_detect(frame)

    def stop_stream(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_stop.setEnabled(False)
        self.btn_img.setEnabled(True)
        self.btn_video.setEnabled(True)
        self.btn_cam.setEnabled(True)

    def save_result(self):
        if self.annotated is None:
            QMessageBox.information(self, "无结果", "请先打开图片或视频进行检测")
            return
        out_dir = ROOT / "runs" / "detect" / "gui"
        out_dir.mkdir(parents=True, exist_ok=True)
        default = str(out_dir / f"result_{datetime.now():%Y%m%d_%H%M%S}.jpg")
        path, _ = QFileDialog.getSaveFileName(self, "保存检测结果", default, "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        ok, buf = cv2.imencode(Path(path).suffix or ".jpg", self.annotated)
        if ok:
            buf.tofile(path)  # 兼容中文路径
            self.statusBar().showMessage(f"已保存: {path}")
        else:
            QMessageBox.warning(self, "保存失败", "图像编码失败")

    def closeEvent(self, event):
        self.stop_stream()
        super().closeEvent(event)


def main():
    weights = find_weights()
    if not weights:
        app = QApplication(sys.argv)
        QMessageBox.critical(None, "缺少权重", "未找到 runs/train/*/weights/best.pt，请先运行 train_road.py 完成训练")
        return
    app = QApplication(sys.argv)
    win = MainWindow(weights)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
