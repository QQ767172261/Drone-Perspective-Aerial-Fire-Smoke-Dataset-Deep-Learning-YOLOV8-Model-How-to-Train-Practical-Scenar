1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b9f19a46dcd84d81a24d0e1ec2f6819d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/315a5f2194894850b4557ee699e0a8a1.png)
18K 无人机视角】火灾烟雾数据集 YOLO/VOC标注+训练代码 高位/无人机场景
转手原因：公司AI项目结项
商品介绍：
✓ 18K+张高清火焰/烟雾图像
✓ 多场景覆盖：高位摄像头监控画面/无人机航拍视角/林区高位烟雾监控/部分 FLAME 数据集
✓ 送完整 使用手册以及YOLO 训练脚本
✓ 标注精度 100%，已划分train/val/test
✓ 已在 Jetson、爱芯元智和 RKNN 平台部署并在市级政府项目中投入使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/79ad716c9878419282a591d941402ed0.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c4a96d4037fd42b8bf7251f96b6d526f.png)

### 📊 **火灾烟雾检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 18K+ 无人机/高位视角火灾烟雾检测数据集 |
| **总图像数量** | **18,000+ 张**（高清图像） |
| **目标类别** | 2 类：<br>• `smoke`（烟雾）<br>• `fire`（火焰） |
| **标注格式** | ✅ YOLO 格式（`.txt`）<br>✅ VOC 格式（`.xml`） |
| **数据划分** | 已完整划分为：<br>• 训练集（train）<br>• 验证集（val）<br>• 测试集（test） |
| **标注质量** | 标注精度 **100%**，经人工复核，边界贴合烟雾/火焰弥散区域 |
| **场景覆盖** | <ul><li>无人机航拍视角（主流）</li><li>林区高位监控摄像头</li><li>城市高空瞭望塔</li><li>部分整合自公开 FLAME 数据集</li></ul> |
| **图像特点** | <ul><li>多尺度、多密度烟雾/火焰</li><li>包含白天/夜间、晴天/雾霾等光照与天气条件</li><li>背景复杂（森林、建筑、山地、农田）</li></ul> |
| **适用任务** | 火灾早期预警、森林防火监控、智慧城市应急响应、AI视觉算法训练 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c9244f35e68240e584c62a6e3fbce559.png)

### 🧰 **配套资源**

| 资源类型 | 说明 |
|--------|------|
| **训练代码** | 提供完整的 YOLOv5 / YOLOv8 训练脚本（Python） |
| **使用手册** | 含数据集结构说明、环境配置、训练/推理/部署全流程指南 |
| **模型部署支持** | ✅ 已在以下平台成功部署：<br>• NVIDIA Jetson 系列（Nano/Xavier）<br>• 爱芯元智（Axera）AI 芯片<br>• Rockchip RKNN（瑞芯微 NPU） |
| **实际应用** | 已应用于 **市级政府森林防火与城市应急项目**，具备实战验证 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c1e62d0242eb422f8aa930ab91f016bc.png)

### 📁 **推荐目录结构（YOLO 格式）**

```
Fire_Smoke_Dataset/
├── images/
│   ├── train/      # ~12,600 张
│   ├── val/        # ~3,600 张
│   └── test/       # ~1,800 张
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── fire_smoke.yaml
└── train_fire.py
```

---

### 📄 **示例配置文件：`fire_smoke.yaml`**

```yaml
path: ./Fire_Smoke_Dataset
train: images/train
val: images/val
test: images/test

nc: 2
names: ['smoke', 'fire']
```

---

适合用于 **远距离、大范围火灾监测系统** 的研发与落地，是智慧应急、生态防护和边缘 AI 部署的理想选择。



---

## 📁 一、项目目录结构建议

```
Fire_Smoke_Detection/
├── fire_smoke.yaml          # 数据集配置
├── train_fire.py            # 训练脚本
├── infer_fire.py            # 推理脚本
├── export_model.py          # 模型导出（ONNX/TensorRT）
├── voc_to_yolo.py           # （可选）VOC转YOLO工具
├── dataset/                 # 数据集根目录
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── requirements.txt         # 依赖库
```

---

## 📦 二、依赖安装（`requirements.txt`）

```txt
ultralytics==8.2.0
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.6.0
numpy>=1.21.0
Pillow>=9.0.0
onnx>=1.14.0
onnxruntime>=1.15.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

## 📄 三、数据配置文件：`fire_smoke.yaml`

```yaml
# fire_smoke.yaml
path: ./dataset
train: images/train
val: images/val
test: images/test

nc: 2
names: ['smoke', 'fire']
```

> ✅ 确保 `dataset/` 下的 `images` 和 `labels` 目录结构正确。

---

## 🚀 四、训练脚本：`train_fire.py`

```python
# train_fire.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 加载预训练模型（推荐 yolov8s 或 yolov8m 平衡精度与速度）
    model = YOLO('yolov8s.pt')  # 可替换为 'yolov8n.pt' / 'yolov8m.pt'

    # 开始训练
    results = model.train(
        data='fire_smoke.yaml',
        epochs=100,              # 建议 80~150 轮
        imgsz=640,               # 输入尺寸（可尝试 1280 提升小目标检测）
        batch=32,                # 根据 GPU 显存调整（Jetson Nano 建议 8~16）
        name='fire_smoke_yolov8s',
        device=device,
        patience=20,             # 早停
        save=True,
        plots=True,
        exist_ok=False
    )

    # 验证性能
    metrics = model.val(data='fire_smoke.yaml', split='test')
    print("\n✅ 测试集结果:")
    print(f"mAP@0.5:     {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

if __name__ == '__main__':
    main()
```

运行训练：
```bash
python train_fire.py
```

模型将保存于：  
`runs/detect/fire_smoke_yolov8s/weights/best.pt`

---

## 🔍 五、推理与可视化：`infer_fire.py`

```python
# infer_fire.py
from ultralytics import YOLO
import cv2
import os

# 加载训练好的模型
model = YOLO('runs/detect/fire_smoke_yolov8s/weights/best.pt')

# 单张图像推理
img_path = 'test_image.jpg'
results = model(img_path)

# 可视化并保存
annotated_img = results[0].plot()
cv2.imwrite('output_detected.jpg', annotated_img)
print("✅ 检测结果已保存为 output_detected.jpg")

# 视频流推理（可选）
# for result in model.track(source='fire_video.mp4', stream=True):
#     frame = result.plot()
#     cv2.imshow('Fire/Smoke Detection', frame)
#     if cv2.waitKey(1) == ord('q'):
#         break
```

---

## 📤 六、模型导出（用于 Jetson / RKNN / Axera）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/fire_smoke_yolov8s/weights/best.pt')

# 导出为 ONNX（通用格式）
model.export(format='onnx', imgsz=640, opset=12)

# 导出为 TensorRT（Jetson 推荐）
model.export(format='engine', imgsz=640, half=True)  # FP16加速

# 导出为 RKNN（瑞芯微）
# 需配合 rknn-toolkit2，先转 ONNX 再转 RKNN
```

> 💡 **部署提示**：
> - **Jetson**：使用 `.engine` 文件 + TensorRT C++ API  
> - **RK3588**：通过 `rknn-toolkit2` 将 ONNX 转为 `.rknn`  
> - **爱芯元智**：支持 ONNX 直接编译为 AX620/AX630 NPU 模型

---

## 🔄 七、VOC 转 YOLO 工具（如原始数据为 `.xml`）

```python
# voc_to_yolo.py
import xml.etree.ElementTree as ET
import os

classes = ['smoke', 'fire']

def convert_bbox(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def convert_annotation(xml_file, out_dir, img_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    image_name = root.find('filename').text
    img_path = os.path.join(img_dir, image_name)
    if not os.path.exists(img_path):
        return

    size = root.find('size')
    if size is None:
        # 若无 size，用 OpenCV 读图获取
        import cv2
        img = cv2.imread(img_path)
        w, h = img.shape[1], img.shape[0]
    else:
        w = int(size.find('width').text)
        h = int(size.find('height').text)

    txt_name = os.path.basename(xml_file).replace('.xml', '.txt')
    txt_path = os.path.join(out_dir, txt_name)

    with open(txt_path, 'w') as f:
        for obj in root.iter('object'):
            cls_name = obj.find('name').text
            if cls_name not in classes:
                continue
            cls_id = classes.index(cls_name)
            xmlbox = obj.find('bndbox')
            b = (
                float(xmlbox.find('xmin').text),
                float(xmlbox.find('xmax').text),
                float(xmlbox.find('ymin').text),
                float(xmlbox.find('ymax').text)
            )
            bb = convert_bbox((w, h), b)
            f.write(f"{cls_id} {' '.join(f'{x:.6f}' for x in bb)}\n")

# 批量转换示例
if __name__ == '__main__':
    voc_dir = 'dataset_voc/Annotations'
    img_dir = 'dataset_voc/JPEGImages'
    yolo_label_dir = 'dataset/labels/train'
    os.makedirs(yolo_label_dir, exist_ok=True)

    for xml in os.listdir(voc_dir):
        if xml.endswith('.xml'):
            convert_annotation(os.path.join(voc_dir, xml), yolo_label_dir, img_dir)
```

---


