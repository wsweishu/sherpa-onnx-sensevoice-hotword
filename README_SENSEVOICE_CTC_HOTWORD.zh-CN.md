# 基于 sherpa-onnx 的 SenseVoice CTC 热词探索

这是一个个人实验性补丁集。它基于优秀的
[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)，尝试为离线
SenseVoice 模型探索以下能力：

- CTC prefix beam search；
- 基于 `ContextGraph` 的热词加权；
- 每个短语独立权重；
- 中文、英文和多词英文短语的 token 编码；
- Android AssetManager 热词文件读取；
- 与现有 `OfflineRecognizer` 接口兼容的配置入口。

本项目不是一个独立重写的语音识别框架，也不是新的流式声学模型。绝大部分能力、
工程结构和公共接口均来自 sherpa-onnx；本补丁只聚焦于 SenseVoice CTC
解码与热词加权的可行性验证。

它可以与 VAD、PCM 连续采集和重复离线解码组合，实现 simulated streaming，
但本仓库修改的是 SenseVoice 的 CTC 解码阶段。

## 致谢与参考

本次探索建立在以下项目和工作之上：

- [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
  - 提供 SenseVoice ONNX 推理、`OfflineRecognizer`、Android JNI/Kotlin
    binding、VAD、`ContextGraph` 和跨平台构建体系；
  - 本仓库保留上游完整 Git 历史和许可证，以准确呈现原作者贡献。
- [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
  - 提供 SenseVoice 模型及其研究成果。
- [pengzhendong/streaming-sensevoice](https://github.com/pengzhendong/streaming-sensevoice)
  - 其 “Pseudo Streaming SenseVoice with Hotwords” 实践对本项目理解
    SenseVoice 分块/伪流式处理、实时麦克风交互和热词应用方式提供了重要参考；
  - 本仓库没有直接复制该项目的 Python 实现，而是在 sherpa-onnx C++ 解码路径中
    独立实现 CTC prefix beam search，并复用 sherpa-onnx 的 `ContextGraph`。

感谢上述项目作者和贡献者。本仓库只是一次针对具体需求的工程探索，不代表上游官方
方案，也不主张替代原项目。

## 基线

- 上游仓库：`https://github.com/k2-fsa/sherpa-onnx`
- 开发基线提交：`a2b7ab97e7ba7d6255894eb85691b8967517fce2`
- 已验证 SenseVoice 模型：
  `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17`
- 已验证 ONNX Runtime：`1.24.3`
- 已验证 Android ABI：`arm64-v8a`、`x86_64`

## 实现结构

主要新增文件：

```text
sherpa-onnx/csrc/
  offline-ctc-prefix-beam-search-decoder.h
  offline-ctc-prefix-beam-search-decoder.cc
  offline-ctc-prefix-beam-search-decoder-test.cc
  sense-voice-hotwords.h
  sense-voice-hotwords.cc
  sense-voice-hotwords-test.cc
```

主要接入点：

- `offline-recognizer-sense-voice-impl.h`
  - `greedy_search` 保持原行为；
  - `modified_beam_search` 选择新的 CTC prefix beam decoder；
  - 从文件系统或 Android assets 加载热词。
- `offline-recognizer.cc`
  - 复用已有 `decoding_method`、`max_active_paths`、`hotwords_file`
    和 `hotwords_score` 配置。
- `context-graph.*`
  - 复用 sherpa-onnx 原有上下文图进行前缀状态推进、加分和回退。

调用方输入仍是 PCM，输出仍是 `OfflineRecognizerResult`。不需要增加新的
recognizer、stream 或 result 类型。

## 解码配置

SenseVoice 支持两种模式：

| `decoding_method` | 行为 |
| --- | --- |
| `greedy_search` | 上游原始贪心 CTC 解码 |
| `modified_beam_search` | CTC prefix beam search，可使用热词 |

核心参数：

| 参数 | 说明 | 推荐起点 |
| --- | --- | --- |
| `max_active_paths` | 每帧保留的前缀数量 | `8` |
| `hotwords_file` | UTF-8 热词文件路径或 Android asset 路径 | 必填 |
| `hotwords_score` | 全局 token 热词分数 | `0.5` |

内部候选 token 数量为：

```text
top_k = max(20, max_active_paths * 4)
```

提高 beam 会增加 CPU、内存和解码时间。移动端建议先用
`max_active_paths=8`，再根据真机实时率调整。

## 热词文件

示例位于：

```text
scripts/sense-voice/hotwords.txt
```

请在运行 Demo 或打包 Android 应用之前，把需要测试的热词填入该文件。热词文件
是运行时配置，不会被固化进 C++ 算法；因此：

- PC 命令行：修改文件后直接重新运行，无需重新编译；
- Android：修改 assets 中的热词文件后需要重新打包 APK，但无需重新编译 JNI；
- 只有修改 C++ 解码器本身时才需要重新编译 sherpa-onnx。

支持两种格式：

```text
# phrase weight
Jarvis 3.0
React Native 2.0
贾维斯 3.0
SenseVoice :2.5
```

- 空行和 `#` 注释会被忽略。
- 行尾浮点数或 `:浮点数` 表示短语权重。
- 未提供独立权重时使用全局 `hotwords_score`。
- ASCII 热词会额外生成小写 token 路径，匹配不区分输入大小写。
- 最终输出大小写仍由获胜的模型 token 决定。
- 无法根据 `tokens.txt` 完整编码的热词会被跳过并输出警告。

### 权重建议

权重没有人为设置的硬上限，但过高会造成相似发音误命中：

| 短语权重 | 建议 |
| --- | --- |
| `0.5` 到 `1.5` | 轻微增强 |
| `2.0` 到 `3.0` | 常用范围 |
| `3.0` 到 `5.0` | 强增强，需要真机评估误触发 |
| 大于 `5.0` | 通常不建议 |

热词效果同时受到全局 `hotwords_score`、短语权重、音频质量和模型原始概率影响。
建议一次只调一个参数，并同时测试目标词、相似词和普通句子。

## 五分钟运行 Demo

仓库提供：

```text
scripts/sense-voice/run-ctc-hotword-demo.sh
```

它会对同一个 WAV 依次运行：

1. 上游原始 `greedy_search`；
2. 本补丁的 `modified_beam_search + hotwords`。

### 1. 准备模型

下载并解压：

```text
sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
```

模型目录至少应包含：

```text
model.int8.onnx
tokens.txt
test_wavs/zh.wav
test_wavs/en.wav
```

### 2. 编译

按照下一节完成编译，确保存在：

```text
build/bin/sherpa-onnx-offline
```

### 3. 填写热词

编辑：

```text
scripts/sense-voice/hotwords.txt
```

例如：

```text
Jarvis 3.0
贾维斯 3.0
React Native 2.0
```

### 4. 运行

```bash
./scripts/sense-voice/run-ctc-hotword-demo.sh \
  /path/to/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17 \
  /path/to/test.wav
```

也可以显式传入二进制和热词文件：

```bash
SHERPA_ONNX_OFFLINE=/path/to/sherpa-onnx-offline \
HOTWORDS_FILE=/path/to/my-hotwords.txt \
MAX_ACTIVE_PATHS=8 \
HOTWORDS_SCORE=0.5 \
./scripts/sense-voice/run-ctc-hotword-demo.sh \
  /path/to/model-dir \
  /path/to/test.wav
```

脚本只负责验证离线 CTC 热词效果，不需要麦克风或额外 Python 依赖。

本项目实际验证的一段音频内容为：

```text
Today we test Jarvis speech recognition.
```

输出对比：

```text
greedy_search:
today we test javis speech recognition

modified_beam_search + hotwords:
today we test jarvis speech recognition
```

这只能说明热词在该样本上改变了获胜路径，不代表所有权重和音频环境都适用。
实际项目仍需使用自己的口音、设备、噪声和相似词回归集调参。

## Linux PC 编译

### 依赖

- CMake
- C++17 编译器
- Git
- Python 3
- ONNX Runtime 开发包

推荐使用 ONNX Runtime `1.24.3` shared package。开发过程中发现
`1.24.4` static Linux 包加载上述 SenseVoice int8 模型时会在进入解码器前
崩溃，因此不能用该结果判断本功能是否正确。

### 配置与编译

```bash
git clone https://github.com/wsweishu/sherpa-onnx-sensevoice-hotword.git
cd sherpa-onnx-sensevoice-hotword

export SHERPA_ONNXRUNTIME_INCLUDE_DIR=/path/to/onnxruntime/include
export SHERPA_ONNXRUNTIME_LIB_DIR=/path/to/onnxruntime/lib

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DSHERPA_ONNX_ENABLE_TESTS=ON \
  -DSHERPA_ONNX_ENABLE_CHECK=OFF \
  -DSHERPA_ONNX_ENABLE_PYTHON=OFF

cmake --build build --parallel
```

运行新增测试：

```bash
./build/bin/offline-ctc-prefix-beam-search-decoder-test
./build/bin/sense-voice-hotwords-test
```

## 手动命令行使用

下载并解压 SenseVoice int8 模型后：

```bash
./build/bin/sherpa-onnx-offline \
  --sense-voice-model=/path/to/model.int8.onnx \
  --tokens=/path/to/tokens.txt \
  --decoding-method=modified_beam_search \
  --max-active-paths=8 \
  --hotwords-file=./scripts/sense-voice/hotwords.txt \
  --hotwords-score=0.5 \
  /path/to/test.wav
```

对照贪心结果：

```bash
./build/bin/sherpa-onnx-offline \
  --sense-voice-model=/path/to/model.int8.onnx \
  --tokens=/path/to/tokens.txt \
  --decoding-method=greedy_search \
  /path/to/test.wav
```

建议保留一组固定 WAV 回归集，同时记录：

- greedy 文本；
- hotword beam 文本；
- 实时率；
- 目标热词命中率；
- 非目标句误命中率。

## Android 编译

### 直接使用预编译库

不想配置 NDK/CMake 时，可以从
[GitHub Releases](https://github.com/wsweishu/sherpa-onnx-sensevoice-hotword/releases)
下载对应 ABI 的预编译包：

```text
sherpa-onnx-sensevoice-hotword-android-arm64-v8a.zip
sherpa-onnx-sensevoice-hotword-android-x86_64.zip
```

每个包包含：

```text
jniLibs/<abi>/libsherpa-onnx-jni.so
jniLibs/<abi>/libonnxruntime.so
kotlin-api/
assets/sense-voice-hotwords.txt
consumer-rules.pro
README.txt
SHA256SUMS.txt
```

复制到 Android module：

```text
app/src/main/jniLibs/<abi>/
app/src/main/java/com/k2fsa/sherpa/onnx/
app/src/main/assets/sense-voice-hotwords.txt
```

并将 `consumer-rules.pro` 的内容加入应用或库模块的 ProGuard 配置。

注意：

- 两个 `.so` 必须一起使用，不要与其他 ONNX Runtime 版本混搭；
- `kotlin-api` 必须与 JNI 同版本，不能只替换 `.so` 后继续使用旧 binding；
- 包中不包含 SenseVoice 模型，需要自行下载模型并放入 assets；
- 预编译包基于实验性提交构建，建议先在目标设备上验证。

### 环境

- Android SDK
- Android NDK，已验证 `27.1.12297006`
- CMake
- Ninja
- JDK

官方脚本默认使用 ONNX Runtime `1.24.3`：

```bash
export ANDROID_NDK=/path/to/android-sdk/ndk/27.1.12297006
export SHERPA_ONNX_ONNXRUNTIME_VERSION=1.24.3
export SHERPA_ONNX_ENABLE_TTS=OFF
export SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=OFF
export SHERPA_ONNX_ENABLE_BINARY=OFF
export SHERPA_ONNX_ENABLE_C_API=OFF
export SHERPA_ONNX_ENABLE_JNI=ON
export BUILD_SHARED_LIBS=ON

./build-android-arm64-v8a.sh
./build-android-x86-64.sh
```

主要产物：

```text
build-android-arm64-v8a/install/lib/libsherpa-onnx-jni.so
build-android-arm64-v8a/install/lib/libonnxruntime.so
build-android-x86-64/install/lib/libsherpa-onnx-jni.so
build-android-x86-64/install/lib/libonnxruntime.so
```

如果直接使用 CMake，必须确保每个 ABI 使用对应的 ONNX Runtime 目录：

```text
SHERPA_ONNXRUNTIME_INCLUDE_DIR=<ort-root>/headers
SHERPA_ONNXRUNTIME_LIB_DIR=<ort-root>/jni/<abi>
```

### Android 工程部署

```text
app/src/main/jniLibs/arm64-v8a/
  libsherpa-onnx-jni.so
  libonnxruntime.so

app/src/main/jniLibs/x86_64/
  libsherpa-onnx-jni.so
  libonnxruntime.so

app/src/main/assets/
  sense-voice-hotwords.txt
  sensevoice-model/model.int8.onnx
  sensevoice-model/tokens.txt
```

如果新编译的 `.so` 体积异常大，可用对应 NDK 的 `llvm-strip`：

```bash
$ANDROID_NDK/toolchains/llvm/prebuilt/<host>/bin/llvm-strip \
  --strip-unneeded libsherpa-onnx-jni.so
```

不要混用不同 ONNX Runtime 版本的头文件和 `libonnxruntime.so`。

## Kotlin 使用

本 fork 复用 sherpa-onnx 的 `OfflineRecognizerConfig`：

```kotlin
val recognizer = OfflineRecognizer(
    assetManager = context.assets,
    config = OfflineRecognizerConfig(
        featConfig = FeatureConfig(
            sampleRate = 16000,
            featureDim = 80,
        ),
        modelConfig = OfflineModelConfig(
            senseVoice = OfflineSenseVoiceModelConfig(
                model = "sensevoice-model/model.int8.onnx",
                language = "auto",
                useInverseTextNormalization = true,
            ),
            tokens = "sensevoice-model/tokens.txt",
            numThreads = 2,
            provider = "cpu",
        ),
        decodingMethod = "modified_beam_search",
        maxActivePaths = 8,
        hotwordsFile = "sense-voice-hotwords.txt",
        hotwordsScore = 0.5f,
    ),
)

val stream = recognizer.createStream()
stream.acceptWaveform(samples, 16000)
recognizer.decode(stream)
val result = recognizer.getResult(stream)
stream.release()
```

修改热词文件后重新打包 APK 即可，不需要重新编译 JNI。

建议 Android 应用启动时先用 `AssetManager.open()` 验证模型、tokens 和热词文件
都存在，再创建 recognizer。这样文件路径错误会变成清晰的初始化错误，而不是留到
本地解码阶段才暴露。

### Release/R8 注意事项

JNI 会按类名、字段名和签名读取 Kotlin 配置对象。Kotlin binding 必须与
编译 JNI 时的 sherpa-onnx 源码版本一致。

例如当前 `OnlineTransducerModelConfig` 必须包含：

```kotlin
var qnnConfig: QnnConfig = QnnConfig()
```

否则创建在线 transducer 或 KeywordSpotter 时会出现：

```text
java.lang.NoSuchFieldError: qnnConfig
```

启用 R8/ProGuard 的 Android 应用应保留 binding：

```proguard
-keep class com.k2fsa.sherpa.onnx.** { *; }
```

## Simulated Streaming 集成

SenseVoice 仍是 offline recognizer。实时交互通常按以下方式实现：

1. 麦克风持续读取 PCM；
2. VAD 判断起声和句尾；
3. 说话期间每隔约 200 ms 对当前累计语音创建不可变快照；
4. 使用单线程 `OfflineRecognizer` 重复解码最新快照；
5. UI 用最新 partial 替换上一版临时文本；
6. VAD 产出完整 segment 后优先执行 final decode；
7. final 原子替换当前 partial，并固化文本。

模型推理不能阻塞 `AudioRecord.read()`。推荐采集、VAD 和解码使用独立执行路径，
并让 partial 队列只保留最新请求，但绝不能因此删除 PCM。

## 已验证行为

- CTC blank 和重复 token 合并；
- prefix beam 候选合并；
- ContextGraph 热词状态推进和回退；
- 热词文件两种权重格式；
- 中文 token 编码；
- ASCII 大小写兼容路径；
- 官方中英文测试 WAV 不会无故插入热词；
- 合成英文句中，贪心识别为 `javis` 时，热词 beam 可恢复为 `jarvis`。

## 已知限制

- 热词只能由模型 `tokens.txt` 中已有 token 组成。
- 权重过高可能导致相似发音误命中。
- 当前实现面向 SenseVoice CTC，不改变其他模型默认解码路径。
- beam search 比 greedy search 消耗更多 CPU 和内存。
- 本仓库不包含大型 SenseVoice 模型文件。
- Android JNI 与 Kotlin binding 必须来自兼容版本。

## 许可证

本 fork 延续上游 sherpa-onnx 的许可证。模型许可证请以对应模型发布页为准。
参考项目 `streaming-sensevoice` 使用 Apache-2.0 License；本仓库未直接引入其
源码。请在分发模型、二进制和应用时分别遵守上游代码及模型的许可证要求。
