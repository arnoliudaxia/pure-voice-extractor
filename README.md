# pure-voice-extractor 口播纯人声片段提取工具


venv_rocm\Scripts\python.exe extract_voice_asr_demucs.py "c:\Users\Administrator\Videos\Radeon ReLive\13933d63-36a2-494c-ba3a-e399188a19dd.m4s" --bgm-threshold 0.01 --skip-whisper


本项目用于从一段口播视频中，识别并提取**纯人声（干声）片段**，过滤掉带有背景音乐（BGM）的部分。

## 已提取结果

- 最终选定的纯人声片段：`OKvoice_002_002165751_002241603.wav`
  - 来源时间：0:49.11 - 0:50.83
  - 内容："朋友们，这转折真的很诡异。"
  - 判定为纯人声（BGM ratio = 0.000）

## 环境准备

项目使用 Python 虚拟环境 `venv`，已安装以下主要依赖：

- `faster-whisper`：语音识别（ASR）
- `demucs`：人声/伴奏源分离
- `torch` / `torchaudio`：深度学习推理
- `soundfile`、`librosa`、`numpy`、`scikit-learn` 等音频处理库

首次使用前确保虚拟环境可用：

**Windows 命令提示符（cmd）：**

```cmd
venv\Scripts\python.exe --version
```

**Git Bash / WSL / Linux / macOS：**

```bash
venv/Scripts/python --version
```

> 注意：Windows 的 `cmd` 使用反斜杠 `\`，而 Git Bash 等类 Unix 环境使用正斜杠 `/`。


## 脚本说明

### 1. `extract_voice_asr_demucs.py`（推荐）

**ASR 语义切分 + Demucs 源分离**

按语义句子切分，再判断每句话是否带 BGM，准确率最高。

```cmd
venv\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --device cuda --concat
```

（Git Bash 用户请使用 `venv/Scripts/python ...`）

常用参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | Whisper 模型：`tiny`/`base`/`small`/`medium`/`large-v3` | `medium` |
| `--language` | 语音识别语言 | `zh` |
| `--initial-prompt` | 提示语，可引导模型输出标点 | 内置中文标点提示词 |
| `--device` | PyTorch 阶段设备（Demucs）：`auto`/`cpu`/`cuda` | `auto` |
| `--whisper-device` | faster-whisper 设备：`auto`/`cpu`/`cuda` | `auto` |
| `--max-pause` | 超过此停顿（秒）则切分句子 | `1.0` |
| `--bgm-threshold` | BGM 能量比阈值，低于此值为纯人声 | `0.15` |
| `--output-dir` | 输出目录 | `voice_segments_asr` |
| `--skip-whisper` | 跳过 `transcribe(...)`，复用已有 `whisper_transcript.txt` | - |
| `--concat` | 同时生成纯人声拼接文件 | - |

示例（使用 large-v3 模型以获得更精细的标点）：

```cmd
venv\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --model large-v3 --device cuda --concat --output-dir result_large
```

如果你已经跑过一次 Whisper，只想重新执行后面的分句 / Demucs / 导出流程，可以使用：

```cmd
venv\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --device cuda --skip-whisper --output-dir result_large
```

> `--skip-whisper` 只会跳过 `transcribe(...)` 这一步；脚本会从输出目录中的 `whisper_transcript.txt` 读取缓存转写结果，然后继续运行 `split_sentences(...)` 和后续步骤。
>
> 注意：`--skip-whisper` 依赖 `whisper_transcript.txt` 已存在；如果该文件不存在，脚本会报错。
>
> 不使用 `--skip-whisper` 时，脚本会在运行开始前清空 `--output-dir`。使用 `--skip-whisper` 时不会清空整个输出目录，以保留缓存转写文件，但会重建后续产物（如 `all_segments.txt`、`pure_voice/`、`with_bgm/`）。

每次运行后还会额外输出：
- `whisper_transcript.txt`：Whisper 原始 segment 结果（开始时间、结束时间、文本）
- `whisper_sentences.txt`：经过“标点 + 停顿”切分后的句子结果

终端最后还会列出 `pure_voice` 中的片段，按 `bgm_ratio` 从小到大排序，便于人工挑选最干净的干声片段。

文件命名规则：
- `pure_voice/voice_XXX_...wav`
- `with_bgm/bgm_XXX_...wav`

其中 `XXX` 使用**切分完成后的全局句子序号**，不会再对 `pure_voice` 和 `with_bgm` 分别单独编号。

### 2. `extract_voice_vad_demucs.py`

**VAD 语音活动检测 + Demucs 源分离**

不按语义，仅按语音停顿切分。适合语速较慢、停顿明显的口播。

```cmd
venv\Scripts\python.exe extract_voice_vad_demucs.py "input.mp4" --concat
```

常用参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--bgm-threshold` | BGM 能量比阈值 | `0.15` |
| `--vad-threshold` | VAD 检测阈值 | `0.5` |
| `--min-speech-ms` | 最小语音片段长度（毫秒） | `400` |
| `--min-silence-ms` | 切分片段的最小静音长度（毫秒） | `50` |
| `--speech-pad-ms` | 片段头尾留白（毫秒） | `30` |
| `--output-dir` | 输出目录 | `voice_segments_vad` |

### 3. `extract_voice_segments.py`（旧版，不推荐）

固定窗口 + 频谱聚类。已被 ASR/VAD 方案替代，仅作保留参考。

## 输出目录结构

以 `extract_voice_asr_demucs.py` 为例：

```
voice_segments_asr/
├── whisper_transcript.txt
├── whisper_sentences.txt
├── pure_voice/
│   ├── voice_001_*.wav
│   ├── voice_003_*.wav
│   └── voice_all_concat.wav
├── with_bgm/
│   ├── bgm_002_*.wav
│   └── ...
└── all_segments.txt
```

- `whisper_transcript.txt`：Whisper 原始 segment 结果
- `whisper_sentences.txt`：句子级切分结果
- `pure_voice/`：判定为纯人声的片段
- `with_bgm/`：判定为带 BGM 的片段
- `all_segments.txt`：全部片段的时间、文本、BGM ratio、类型

> `pure_voice/` 和 `with_bgm/` 中的文件名编号与切分后的全局句子序号一致，因此两边的编号可能会跳号，这是正常行为。

## 工作原理

1. **提取音频**：用 ffmpeg 从视频中提取音频。
2. **语音识别**：用 faster-whisper 转写全文，并输出词级时间戳。
3. **语义切分**：根据标点符号和停顿，将连续文本切分为句子级片段。
4. **源分离**：用 Demucs 将整段音频分离为 `vocals`（人声）和 `no_vocals`（伴奏/BGM）。
5. **BGM 检测**：对每个句子计算 `no_vocals 能量 / 总能量`，低于阈值即判定为纯人声。
6. **导出片段**：分别导出纯人声和带 BGM 的片段。

## 注意事项

- 首次运行会下载 Whisper 模型和 Demucs 模型，耗时取决于网络。
- Demucs 在 CPU 上运行较慢，一段 3-4 分钟的音频约需 3-5 分钟。
- BGM 阈值 0.15 偏保守；如需保留更多片段，可适当提高（如 0.20）。

## 常见问题

### 1. `.m4s` 文件无法处理

`.m4s` 是流媒体分片格式（常见于 B 站缓存），可能只包含视频或只包含音频：

- 如果是**纯音频** `.m4s`：脚本通常可以直接处理。
- 如果是**纯视频** `.m4s`（无音轨）：脚本会报错。
- 如果 ffmpeg 无法识别：可尝试将扩展名改为 `.mp4` 或 `.m4a` 后再运行。

检查文件是否有音轨：

```cmd
venv\Scripts\ffprobe.exe -i "你的文件.m4s"
```

如果 `.m4s` 只有视频、没有音频，需要先找到对应的音频 `.m4s` 文件，合并为完整视频后再处理。

### 2. 提示 `venv` 不是内部或外部命令

说明你在 Windows `cmd` 中使用了正斜杠 `/`。请改用反斜杠：

```cmd
venv\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4"
```

或在文件资源管理器的地址栏直接输入 `cmd` 打开命令窗口，确保当前目录在项目根目录下。

### 3. 我有 AMD GPU，能加速吗？

可以。本项目已经配置了 **ROCm on Windows** 环境（`venv_rocm`），支持 AMD 显卡加速 PyTorch 路径。

**当前支持范围：**
- `extract_voice_asr_demucs.py`：**Demucs** 使用 AMD GPU；**faster-whisper** 仍使用 CPU
- `extract_voice_vad_demucs.py`：**Silero VAD** 和 **Demucs** 都可使用 AMD GPU

**注意：**
- ROCm on Windows 目前只支持 **Python 3.12** 和特定 AMD 显卡（如 RX 7900 XTX、RX 9070 系列等）。
- 需要提前安装 AMD 的 **PyTorch on Windows Preview** 驱动。
- `faster-whisper` 基于 CTranslate2，目前不支持 ROCm；因此在 AMD 环境下会自动回退到 **CPU**。
- 脚本里的 `--device cuda` 对 PyTorch 来说既可能表示 NVIDIA CUDA，也可能表示 AMD ROCm/HIP。

#### 已配置好的 ROCm 环境

项目根目录下已有：

- `venv_rocm/`：Python 3.12 + PyTorch ROCm 的虚拟环境
- `python312/`：便携版 Python 3.12 解释器

#### 使用 ROCm 运行脚本

```cmd
venv_rocm\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --device cuda --concat
venv_rocm\Scripts\python.exe extract_voice_vad_demucs.py "input.mp4" --device cuda --concat
```

运行时脚本会打印：
- 检测到的 PyTorch 后端（CPU / NVIDIA CUDA / AMD ROCm）
- PyTorch 实际使用设备
- `extract_voice_asr_demucs.py` 中 faster-whisper 的最终设备

如果检测到 ROCm，ASR 脚本会在必要时设置 `KMP_DUPLICATE_LIB_OK=TRUE`，以避免 faster-whisper 与 ROCm 的 OpenMP 运行时冲突。

如果你在 AMD 环境下显式传入 `--whisper-device cuda`，脚本也会自动降级为 `cpu` 并给出提示。

因此在 AMD 上，通常推荐：
- `extract_voice_asr_demucs.py`：直接使用 `--device cuda`，让 Demucs 跑 GPU，Whisper 自动跑 CPU
- `extract_voice_vad_demucs.py`：直接使用 `--device cuda`，让 VAD + Demucs 都跑 GPU

ASR 脚本的推荐示例：

```cmd
venv_rocm\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --device cuda --whisper-device auto --concat
```

VAD 脚本的推荐示例：

```cmd
venv_rocm\Scripts\python.exe extract_voice_vad_demucs.py "input.mp4" --device cuda --concat
```

由于 Whisper 仍在 CPU 上，AMD 环境下整体耗时的瓶颈通常仍然是转写阶段，而不是 Demucs。

#### 如果 ROCm 环境损坏，重装步骤

1. 确保已安装 AMD PyTorch on Windows Preview 驱动。
2. 删除 `venv_rocm/` 和 `python312/`。
3. 重新创建 Python 3.12 虚拟环境并安装 ROCm SDK + PyTorch：

   ```cmd
   # 1. 下载并解压 Python 3.12 embeddable package 到 python312/
   # 2. 启用 site：编辑 python312\python312._pth，取消 import site 注释
   # 3. 安装 pip：python312\python.exe get-pip.py
   # 4. 安装 virtualenv：python312\python.exe -m pip install virtualenv
   # 5. 创建 venv：python312\Scripts\virtualenv.exe venv_rocm

   # 6. 安装 ROCm SDK 组件和 PyTorch
   venv_rocm\Scripts\python.exe -m pip install --no-cache-dir --no-deps ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm_sdk_core-0.1.dev0-py3-none-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm_sdk_devel-0.1.dev0-py3-none-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm_sdk_libraries_custom-0.1.dev0-py3-none-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm-0.1.dev0.tar.gz ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torch-2.9.0+rocmsdk20251116-cp312-cp312-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torchaudio-2.9.0+rocmsdk20251116-cp312-cp312-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torchvision-0.24.0+rocmsdk20251116-cp312-cp312-win_amd64.whl

   # 7. 安装 PyTorch 依赖
   venv_rocm\Scripts\python.exe -m pip install typing_extensions filelock fsspec jinja2 networkx sympy setuptools pillow numpy

   # 8. 安装项目依赖
   venv_rocm\Scripts\python.exe -m pip install faster-whisper demucs soundfile librosa scipy scikit-learn pydub imageio-ffmpeg
   ```

4. 验证 GPU 是否被识别：

   ```cmd
   venv_rocm\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
   ```

## 原始视频

- `d5e7b775-f11d-49a5-9183-60afbb604259.mp4`

### 2. `extract_voice_vad_demucs.py`

**VAD 语音活动检测 + Demucs 源分离**

不按语义，仅按语音停顿切分。适合语速较慢、停顿明显的口播。

```cmd
venv\Scripts\python.exe extract_voice_vad_demucs.py "input.mp4" --concat
```

常用参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--bgm-threshold` | BGM 能量比阈值 | `0.15` |
| `--vad-threshold` | VAD 检测阈值 | `0.5` |
| `--min-speech-ms` | 最小语音片段长度（毫秒） | `400` |
| `--min-silence-ms` | 切分片段的最小静音长度（毫秒） | `50` |
| `--speech-pad-ms` | 片段头尾留白（毫秒） | `30` |
| `--output-dir` | 输出目录 | `voice_segments_vad` |

### 3. `extract_voice_segments.py`（旧版，不推荐）

固定窗口 + 频谱聚类。已被 ASR/VAD 方案替代，仅作保留参考。

## 输出目录结构

以 `extract_voice_asr_demucs.py` 为例：

```
voice_segments_asr/
├── pure_voice/
│   ├── voice_001_*.wav
│   ├── voice_002_*.wav
│   └── voice_all_concat.wav
├── with_bgm/
│   ├── bgm_001_*.wav
│   └── ...
└── all_segments.txt
```

- `pure_voice/`：判定为纯人声的片段
- `with_bgm/`：判定为带 BGM 的片段
- `all_segments.txt`：全部片段的时间、文本、BGM ratio、类型

## 工作原理

1. **提取音频**：用 ffmpeg 从视频中提取音频。
2. **语音识别**：用 faster-whisper 转写全文，并输出词级时间戳。
3. **语义切分**：根据标点符号和停顿，将连续文本切分为句子级片段。
4. **源分离**：用 Demucs 将整段音频分离为 `vocals`（人声）和 `no_vocals`（伴奏/BGM）。
5. **BGM 检测**：对每个句子计算 `no_vocals 能量 / 总能量`，低于阈值即判定为纯人声。
6. **导出片段**：分别导出纯人声和带 BGM 的片段。

## 注意事项

- 首次运行会下载 Whisper 模型和 Demucs 模型，耗时取决于网络。
- Demucs 在 CPU 上运行较慢，一段 3-4 分钟的音频约需 3-5 分钟。
- BGM 阈值 0.15 偏保守；如需保留更多片段，可适当提高（如 0.20）。

## 常见问题

### 1. `.m4s` 文件无法处理

`.m4s` 是流媒体分片格式（常见于 B 站缓存），可能只包含视频或只包含音频：

- 如果是**纯音频** `.m4s`：脚本通常可以直接处理。
- 如果是**纯视频** `.m4s`（无音轨）：脚本会报错。
- 如果 ffmpeg 无法识别：可尝试将扩展名改为 `.mp4` 或 `.m4a` 后再运行。

检查文件是否有音轨：

```cmd
venv\Scripts\ffprobe.exe -i "你的文件.m4s"
```

如果 `.m4s` 只有视频、没有音频，需要先找到对应的音频 `.m4s` 文件，合并为完整视频后再处理。

### 2. 提示 `venv` 不是内部或外部命令

说明你在 Windows `cmd` 中使用了正斜杠 `/`。请改用反斜杠：

```cmd
venv\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4"
```

或在文件资源管理器的地址栏直接输入 `cmd` 打开命令窗口，确保当前目录在项目根目录下。

### 3. 我有 AMD GPU，能加速吗？

可以。本项目已经配置了 **ROCm on Windows** 环境（`venv_rocm`），支持 AMD 显卡加速 PyTorch 路径。

**当前支持范围：**
- `extract_voice_asr_demucs.py`：**Demucs** 使用 AMD GPU；**faster-whisper** 仍使用 CPU
- `extract_voice_vad_demucs.py`：**Silero VAD** 和 **Demucs** 都可使用 AMD GPU

**注意：**
- ROCm on Windows 目前只支持 **Python 3.12** 和特定 AMD 显卡（如 RX 7900 XTX、RX 9070 系列等）。
- 需要提前安装 AMD 的 **PyTorch on Windows Preview** 驱动。
- `faster-whisper` 基于 CTranslate2，目前不支持 ROCm；因此在 AMD 环境下会自动回退到 **CPU**。
- 脚本里的 `--device cuda` 对 PyTorch 来说既可能表示 NVIDIA CUDA，也可能表示 AMD ROCm/HIP。

#### 已配置好的 ROCm 环境

项目根目录下已有：

- `venv_rocm/`：Python 3.12 + PyTorch ROCm 的虚拟环境
- `python312/`：便携版 Python 3.12 解释器

#### 使用 ROCm 运行脚本

```cmd
venv_rocm\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --device cuda --concat
venv_rocm\Scripts\python.exe extract_voice_vad_demucs.py "input.mp4" --device cuda --concat
```

运行时脚本会打印：
- 检测到的 PyTorch 后端（CPU / NVIDIA CUDA / AMD ROCm）
- PyTorch 实际使用设备
- `extract_voice_asr_demucs.py` 中 faster-whisper 的最终设备

如果检测到 ROCm，ASR 脚本会在必要时设置 `KMP_DUPLICATE_LIB_OK=TRUE`，以避免 faster-whisper 与 ROCm 的 OpenMP 运行时冲突。

如果你在 AMD 环境下显式传入 `--whisper-device cuda`，脚本也会自动降级为 `cpu` 并给出提示。

因此在 AMD 上，通常推荐：
- `extract_voice_asr_demucs.py`：直接使用 `--device cuda`，让 Demucs 跑 GPU，Whisper 自动跑 CPU
- `extract_voice_vad_demucs.py`：直接使用 `--device cuda`，让 VAD + Demucs 都跑 GPU

ASR 脚本的推荐示例：

```cmd
venv_rocm\Scripts\python.exe extract_voice_asr_demucs.py "input.mp4" --device cuda --whisper-device auto --concat
```

VAD 脚本的推荐示例：

```cmd
venv_rocm\Scripts\python.exe extract_voice_vad_demucs.py "input.mp4" --device cuda --concat
```

由于 Whisper 仍在 CPU 上，AMD 环境下整体耗时的瓶颈通常仍然是转写阶段，而不是 Demucs。

#### 如果 ROCm 环境损坏，重装步骤

1. 确保已安装 AMD PyTorch on Windows Preview 驱动。
2. 删除 `venv_rocm/` 和 `python312/`。
3. 重新创建 Python 3.12 虚拟环境并安装 ROCm SDK + PyTorch：

   ```cmd
   # 1. 下载并解压 Python 3.12 embeddable package 到 python312/
   # 2. 启用 site：编辑 python312\python312._pth，取消 import site 注释
   # 3. 安装 pip：python312\python.exe get-pip.py
   # 4. 安装 virtualenv：python312\python.exe -m pip install virtualenv
   # 5. 创建 venv：python312\Scripts\virtualenv.exe venv_rocm

   # 6. 安装 ROCm SDK 组件和 PyTorch
   venv_rocm\Scripts\python.exe -m pip install --no-cache-dir --no-deps ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm_sdk_core-0.1.dev0-py3-none-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm_sdk_devel-0.1.dev0-py3-none-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm_sdk_libraries_custom-0.1.dev0-py3-none-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/rocm-0.1.dev0.tar.gz ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torch-2.9.0+rocmsdk20251116-cp312-cp312-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torchaudio-2.9.0+rocmsdk20251116-cp312-cp312-win_amd64.whl ^
     https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torchvision-0.24.0+rocmsdk20251116-cp312-cp312-win_amd64.whl

   # 7. 安装 PyTorch 依赖
   venv_rocm\Scripts\python.exe -m pip install typing_extensions filelock fsspec jinja2 networkx sympy setuptools pillow numpy

   # 8. 安装项目依赖
   venv_rocm\Scripts\python.exe -m pip install faster-whisper demucs soundfile librosa scipy scikit-learn pydub imageio-ffmpeg
   ```

4. 验证 GPU 是否被识别：

   ```cmd
   venv_rocm\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
   ```

## 原始视频

- `d5e7b775-f11d-49a5-9183-60afbb604259.mp4`
