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
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        engine = TinyAiEngine(binding.applicationContext)
        channel = MethodChannel(binding.binaryMessenger, "appfactory.tinyai/e3").also {
            it.setMethodCallHandler(this)
        }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        if (call.method !in setOf("open", "openBytes", "inferImage", "classifyAudio", "close")) {
            result.notImplemented()
            return
        }
        val current = engine
        if (current == null) {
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
                        current.open(id, path)
                    }
                    "openBytes" -> {
                        val id = call.argument<String>("modelId")
                            ?: throw IllegalArgumentException("modelId required")
                        val data = call.argument<ByteArray>("bytes")
                            ?: throw IllegalArgumentException("Uint8List source model required")
                        current.openVerifiedBytes(id, data)
                    }
                    "inferImage" -> {
                        val image = call.argument<ByteArray>("image")
                            ?: throw IllegalArgumentException("Uint8List image required")
                        current.inferImage(image)
                    }
                    "classifyAudio" -> {
                        val samples = call.argument<FloatArray>("samples")
                            ?: throw IllegalArgumentException("Float32List samples required")
                        val rate = call.argument<Int>("sampleRate")
                            ?: throw IllegalArgumentException("sampleRate required")
                        current.classifyAudio(samples, rate)
                    }
                    "close" -> {
                        current.close()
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
        worker.execute { current?.close() }
    }
}
