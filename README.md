# Depth Spatial Demo

一个用于验证「手机照片 → 本地深度估计 → 2.5D 空间视差」可行性的最小 Android 应用，也是把该能力移植进 [Metheus Spark](https://github.com/Pixfanthav/Metheus) 的前期实验工程。

完全离线运行，使用 ONNX Runtime 在手机 CPU 上执行 Depth Anything 深度模型，不依赖云端服务。

## 下载 APK

到本仓库的 [Releases](../../releases) 页面下载：

| 版本 | 大小 | 模型 | 说明 |
|---|---|---|---|
| **v1.4** | 约 1.37 GB | V2 Small + V3 Small + **V3 Large (FP32)** | 包含全部模型，首次切到 V3 Large 会把 1.3 GB 权重复制到应用私有目录 |
| v1.3 | 83 MB | V2 Small + V3 Small | 轻量包，效果与 v1.4 的 V3 Small 相同 |

安装要求：Android 12（API 31）及以上，arm64-v8a 设备。

## 功能

- **选择照片**：从系统相册选一张图，自动完成解码、EXIF 旋转与缩放。
- **深度估计**：内置 Depth Anything V2 Small / V3 Small（INT8）与 V3 Large（FP32，可选）。
- **空间页**：手指拖动或开启「感应倾斜」，根据深度图产生 2.5D 视差与方向性高光（`Canvas.drawBitmapMesh`）。
- **深度图页**：查看灰度深度图（近处亮、远处暗）。
- **保存深度图**：导出 PNG 到 `Pictures/DepthSpatialDemo`。
- 左上角可随时切换模型，并对当前照片重新推理、对比结果。

## 工程结构

```
app/src/main/java/dev/kroma/depthdemo/
├── DepthEstimator.kt   # 模型加载、预处理、ONNX 推理、归一化（按模型方向/分位裁剪）
├── SpatialView.kt      # 24×24 网格视差 + 拖动/传感器倾斜 + 高光
└── MainActivity.kt     # 选图、三标签切换、保存深度图、传感器注册
```

### 模型处理要点

| 模型 | 输入 | 输出归一化 |
|---|---|---|
| Depth Anything V2 Small INT8 | `[1,3,H,W]`（短边 518，14 对齐） | min-max，数值越大越近 |
| Depth Anything V3 Small INT8 | `[1,1,3,H,W]` | min-max 后取反（V3 数值越大越远） |
| Depth Anything V3 Large FP32 | `[1,1,3,H,W]` | 2%–98% 分位拉伸后取反（原始 metric 深度有天空离群值） |

## 从源码构建

环境：JDK 17+（开发时使用 JDK 21）、Android SDK 35、磁盘预留 ≥ 4 GB（v1.4 的 assets 很大）。

```bash
export ANDROID_HOME=/path/to/android-sdk
./gradlew assembleDebug testDebugUnitTest
```

小模型（V2 Small / V3 Small，约 55 MB）已随仓库提交。V3 Large 的两个文件因 GitHub 单文件 100 MB 限制未入库，构建 v1.4 前先放入 `app/src/main/assets/v3large/`：

```bash
mkdir -p app/src/main/assets/v3large
cd app/src/main/assets/v3large
curl -L -O https://huggingface.co/onnx-community/depth-anything-v3-large/resolve/main/onnx/model.onnx
curl -L -O https://huggingface.co/onnx-community/depth-anything-v3-large/resolve/main/onnx/model.onnx_data
```

## 模型来源与许可

代码以 MIT 许可发布（见 `LICENSE`）。内置模型均来自 Hugging Face 上的 `onnx-community`，原模型由 Depth Anything 团队发布，采用 Apache-2.0 许可：

- [depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small)（INT8）
- [depth-anything-v3-small](https://huggingface.co/onnx-community/depth-anything-v3-small)（本地动态量化为 INT8）
- [depth-anything-v3-large](https://huggingface.co/onnx-community/depth-anything-v3-large)（FP32）

## 已知限制

- 仅支持 arm64-v8a，锁定竖屏，单张图片处理。
- V3 Large 在手机上推理约需 10–25 秒，峰值内存约 2.5 GB，低内存机型可能被系统终止。
- 这是用于验证可行性的演示工程，不是正式产品；正式集成目标为 Metheus Spark。
