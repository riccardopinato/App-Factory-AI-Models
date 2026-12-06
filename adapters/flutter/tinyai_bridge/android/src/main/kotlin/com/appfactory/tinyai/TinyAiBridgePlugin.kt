package com.appfactory.tinyai

import android.os.Handler
import android.os.Looper
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors

/** Async Flutter MethodChannel: never run CPU inference on the Android UI thread. */
class TinyAiBridgePlugin : FlutterPlugin, MethodChannel.MethodCallHandler {
    private var channel: MethodChannel? = null
    private var engine: TinyAiEngine? = null
    private var liteEngine: TinyAiLiteEngine? = null
    private var styleEngine: TinyAiStyleEngine? = null
    @Volatile private var activeModelId: String? = null
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        engine = TinyAiEngine(binding.applicationContext)
        liteEngine = TinyAiLiteEngine(binding.applicationContext)
        styleEngine = TinyAiStyleEngine()
        channel = MethodChannel(binding.binaryMessenger, "appfactory.tinyai/e3").also {
            it.setMethodCallHandler(this)
        }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        if (call.method !in setOf("open", "openBytes", "inferImage", "classifyAudio", "openStyle", "stylize", "close")) {
            result.notImplemented()
            return
        }
        val current = engine
        val lite = liteEngine
        val style = styleEngine
        if (current == null || lite == null || style == null) {
            result.error("DETACHED", "TinyAI plugin is not attached to an engine", null)
            return
        }
        worker.execute {
            try {
                val response: Any? = when (call.method) {
                    "open" -> {
                        val id = call.argument<String>("modelId")
                            ?: throw IllegalArgumentException("modelId required")
                        val path = call.argument<String>("modelPath")
                            ?: throw IllegalArgumentException("modelPath required")
                        if (lite.supports(id)) {
                            val value = lite.open(id, path)
                            current.close()
                            style.close()
                            activeModelId = id
                            value
                        } else {
                            val value = current.open(id, path)
                            lite.close()
                            style.close()
                            activeModelId = id
                            value
                        }
                    }
                    "openBytes" -> {
                        val id = call.argument<String>("modelId")
                            ?: throw IllegalArgumentException("modelId required")
                        val data = call.argument<ByteArray>("bytes")
                            ?: throw IllegalArgumentException("Uint8List source model required")
                        if (lite.supports(id)) {
                            val value = lite.openBytes(id, data)
                            current.close()
                            activeModelId = id
                            value
                        } else {
                            val value = current.openVerifiedBytes(id, data)
                            lite.close()
                            activeModelId = id
                            value
                        }
                    }
                    "inferImage" -> {
                        val image = call.argument<ByteArray>("image")
                            ?: throw IllegalArgumentException("Uint8List image required")
                        if (lite.supports(activeModelId ?: "")) lite.inferImage(image)
                        else current.inferImage(image)
                    }
                    "classifyAudio" -> {
                        val samples = call.argument<FloatArray>("samples")
                            ?: throw IllegalArgumentException("Float32List samples required")
                        val rate = call.argument<Int>("sampleRate")
                            ?: throw IllegalArgumentException("sampleRate required")
                        require(activeModelId == "TAI-034") { "Open TAI-034 first" }
                        current.classifyAudio(samples, rate)
                    }
                    "openStyle" -> {
                        val prediction = call.argument<ByteArray>("prediction")
                            ?: throw IllegalArgumentException("TAI-052 prediction model required")
                        val transfer = call.argument<ByteArray>("transfer")
                            ?: throw IllegalArgumentException("TAI-052 transfer model required")
                        val opened = style.open(prediction, transfer)
                        current.close()
                        lite.close()
                        activeModelId = "TAI-052"
                        opened
                    }
                    "stylize" -> {
                        require(activeModelId == "TAI-052") { "Open TAI-052 first" }
                        val content = call.argument<ByteArray>("content")
                            ?: throw IllegalArgumentException("Content image required")
                        val styleImage = call.argument<ByteArray>("style")
                            ?: throw IllegalArgumentException("Style image required")
                        style.stylize(content, styleImage)
                    }
                    "close" -> {
                        current.close()
                        lite.close()
                        style.close()
                        activeModelId = null
                        null
                    }
                    else -> throw IllegalStateException("unknown method")
                }
                main.post { result.success(response) }
            } catch (e: Exception) {
                main.post {
                    result.error(
                        "TINYAI_NATIVE_ERROR",
                        e.message ?: "Native TinyAI error",
                        null,
                    )
                }
            }
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel?.setMethodCallHandler(null)
        channel = null
        // Drain queued inference work before tearing down resources.
        val current = engine
        engine = null
        val oldLite = liteEngine
        val oldStyle = styleEngine
        liteEngine = null
        styleEngine = null
        activeModelId = null
        worker.execute {
            current?.close()
            oldLite?.close()
            oldStyle?.close()
        }
    }
}
