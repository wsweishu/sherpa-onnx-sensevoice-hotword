# Android 预编译库

GitHub Release 提供 `arm64-v8a` 和 `x86_64` 两个预编译包，用于快速验证
SenseVoice CTC 热词补丁。

## 内容

- `libsherpa-onnx-jni.so`：包含 SenseVoice CTC prefix beam search；
- `libonnxruntime.so`：匹配的 ONNX Runtime 1.24.3；
- `kotlin-api/`：与 JNI 字段和方法签名匹配的 Kotlin binding；
- `sense-voice-hotwords.txt`：可编辑热词示例；
- `consumer-rules.pro`：Release/R8 keep 规则；
- `SHA256SUMS.txt`：包内动态库校验值。

## 集成

以 `arm64-v8a` 为例：

```text
app/src/main/jniLibs/arm64-v8a/libsherpa-onnx-jni.so
app/src/main/jniLibs/arm64-v8a/libonnxruntime.so
app/src/main/java/com/k2fsa/sherpa/onnx/*.kt
app/src/main/assets/sense-voice-hotwords.txt
```

Kotlin binding 建议整套替换。JNI 通过固定类名、字段名和签名访问配置对象，混用旧
binding 可能产生 `NoSuchFieldError`，例如缺失
`OnlineTransducerModelConfig.qnnConfig`。

## 模型

预编译包不包含大型模型。已验证模型：

```text
sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/
  model.int8.onnx
  tokens.txt
```

在 `OfflineRecognizerConfig` 中设置：

```kotlin
decodingMethod = "modified_beam_search"
maxActivePaths = 8
hotwordsFile = "sense-voice-hotwords.txt"
hotwordsScore = 0.5f
```

完整代码和注意事项见
[README_SENSEVOICE_CTC_HOTWORD.zh-CN.md](../README_SENSEVOICE_CTC_HOTWORD.zh-CN.md)。
