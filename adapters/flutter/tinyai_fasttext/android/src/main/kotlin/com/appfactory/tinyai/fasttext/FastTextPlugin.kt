package com.appfactory.tinyai.fasttext

import android.os.Handler
import android.os.Looper
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.security.MessageDigest
import java.util.concurrent.Executors

/** JNI calls are all serialized on a single thread to avoid stale handles. */
internal class FastTextNative {
    init { System.loadLibrary("tinyai_fasttext") }
    external fun open(bytes: ByteArray): Long
    external fun predict(handle: Long, text: String): String
    external fun close(handle: Long)
}

class FastTextPlugin : FlutterPlugin, MethodChannel.MethodCallHandler {
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var channel: MethodChannel? = null
    private var native: FastTextNative? = null
    private var modelHandle: Long = 0
    private var activeModelId: String? = null
    private val checkpoints = mapOf(
        "TAI-001" to Pair(938013, "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"),
        "TAI-025" to Pair(718004, "e59c07ea8162ce7565c5fbd49159c33010d7cd0afd9d591f6ffe212838fbe472"),
        "TAI-026" to Pair(705637, "5acaea12ccdf8bd045e6a41bb4e669ed3fe5e3039197ebafca0445ff3abaf2b6"),
    )

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel = MethodChannel(binding.binaryMessenger, "appfactory.tinyai/fasttext").also {
            it.setMethodCallHandler(this)
        }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        if (call.method !in setOf("open", "identify", "close")) {
            result.notImplemented()
            return
        }
        worker.execute {
            try {
                val value: Any? = when (call.method) {
                    "open" -> {
                        val bytes = call.argument<ByteArray>("bytes")
                            ?: throw IllegalArgumentException("Expected original lid.176.ftz bytes")
                        val modelId = call.argument<String>("modelId") ?: "TAI-001"
                        val registered = checkpoints[modelId]
                            ?: throw IllegalArgumentException("Unregistered fastText E3 model ID")
                        require(bytes.size == registered.first) { "Incorrect source model size" }
                        val hash = MessageDigest.getInstance("SHA-256")
                            .digest(bytes).joinToString("") { "%02x".format(it) }
                        require(hash == registered.second) {
                            "Original fastText TAI-001 checkpoint SHA256 mismatch"
                        }
                        val runtime = native ?: FastTextNative().also { native = it }
                        val candidate = runtime.open(bytes)
                        require(candidate != 0L) { "Native fastText load failed" }
                        if (modelHandle != 0L) runtime.close(modelHandle)
                        modelHandle = candidate
                        activeModelId = modelId
                        mapOf("modelId" to modelId, "sourceSha256" to hash)
                    }
                    "identify" -> {
                        val text = call.argument<String>("text")
                            ?: throw IllegalArgumentException("Input text is required")
                        require(text.isNotBlank() && text.length <= 8192) {
                            "Text must contain 1..8192 characters"
                        }
                        val runtime = native ?: throw IllegalStateException("Open TAI-001 first")
                        require(modelHandle != 0L) { "Open TAI-001 first" }
                        val response = runtime.predict(modelHandle, text)
                        val pieces = response.split('|')
                        require(pieces.size == 2 && pieces[0].startsWith("__label__")) {
                            "Unexpected fastText prediction output"
                        }
                        val probability = pieces[1].toDouble()
                        require(probability.isFinite() && probability in 0.0..1.0) {
                            "Invalid fastText confidence"
                        }
                        val id = activeModelId ?: throw IllegalStateException("Missing E3 model ID")
                        mapOf("modelId" to id,
                              "label" to pieces[0].removePrefix("__label__"),
                              "language" to if (id == "TAI-001") pieces[0].removePrefix("__label__") else "",
                              "confidence" to probability,
                              "task" to when (id) {
                                  "TAI-001" -> "language_id_176"
                                  "TAI-025" -> "english_movie_review_sentiment"
                                  "TAI-026" -> "english_sms_spam"
                                  else -> "unsupported"
                              })
                    }
                    "close" -> {
                        if (modelHandle != 0L) {
                            native?.close(modelHandle)
                            modelHandle = 0
                        }
                        activeModelId = null
                        null
                    }
                    else -> throw IllegalStateException("Unknown fastText method")
                }
                main.post { result.success(value) }
            } catch (e: Exception) {
                main.post { result.error("FASTTEXT_NATIVE_ERROR", e.message, null) }
            } catch (e: LinkageError) {
                main.post { result.error("FASTTEXT_NATIVE_MISSING", e.message, null) }
            }
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel?.setMethodCallHandler(null)
        channel = null
        worker.execute {
            if (modelHandle != 0L) {
                native?.close(modelHandle)
                modelHandle = 0
            }
        }
    }
}
