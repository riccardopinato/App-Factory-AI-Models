package com.appfactory.tinyai.silero

import android.os.Handler
import android.os.Looper
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.security.MessageDigest
import java.util.concurrent.Executors
import kotlin.math.min

/**
 * Exact original source Silero VAD on ONNX Runtime Android CPU.
 *
 * Mirrors published E3 Linux source test:
 * 512-sample frames; prepend 64-sample prior context; 256 float recurrent
 * state; 16 kHz int64 sr scalar. One call = independent clip/state reset.
 */
class SileroVadPlugin : FlutterPlugin, MethodChannel.MethodCallHandler {
    companion object {
        const val MODEL_BYTES = 2204103
        const val MODEL_SHA256 =
            "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
    }

    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var channel: MethodChannel? = null
    private var session: OrtSession? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel = MethodChannel(binding.binaryMessenger, "appfactory.tinyai/silero_vad").also {
            it.setMethodCallHandler(this)
        }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        if (call.method !in setOf("openBytes", "classify", "close")) {
            result.notImplemented()
            return
        }
        worker.execute {
            try {
                val value: Any? = when (call.method) {
                    "openBytes" -> {
                        val bytes = call.argument<ByteArray>("bytes")
                            ?: throw IllegalArgumentException("Expected ONNX source model bytes")
                        require(bytes.size == MODEL_BYTES) { "Silero original model size mismatch" }
                        val hash = MessageDigest.getInstance("SHA-256")
                            .digest(bytes).joinToString("") { "%02x".format(it) }
                        require(hash == MODEL_SHA256) { "Silero original model hash mismatch" }
                        val env = OrtEnvironment.getEnvironment()
                        val options = OrtSession.SessionOptions()
                        val opened = try {
                            env.createSession(bytes, options)
                        } finally {
                            options.close()
                        }
                        try {
                            require(opened.inputNames.containsAll(setOf("input", "state", "sr"))) {
                                "Silero original recurrent input contract changed"
                            }
                        } catch (e: Exception) {
                            opened.close()
                            throw e
                        }
                        session?.close()
                        session = opened
                        null
                    }
                    "classify" -> {
                        val audio = call.argument<FloatArray>("samples")
                            ?: throw IllegalArgumentException("Expected Float32List PCM")
                        val sr = call.argument<Int>("sampleRate")
                            ?: throw IllegalArgumentException("Missing sampleRate")
                        classify(audio, sr)
                    }
                    "close" -> {
                        session?.close()
                        session = null
                        null
                    }
                    else -> throw IllegalStateException("Unsupported method")
                }
                main.post { result.success(value) }
            } catch (e: Exception) {
                main.post { result.error("SILERO_VAD_ERROR", e.message ?: "Inference failed", null) }
            }
        }
    }

    /** Serialized on the same worker executor as open/close. */
    private fun classify(audio: FloatArray, sr: Int): Map<String, Any> {
        val active = session ?: throw IllegalStateException("Open original model before classify")
        require(sr == 16000) { "Silero only supports 16 kHz mono in this adapter" }
        require(audio.size in 512..960000 && audio.all { it.isFinite() && it in -1f..1f }) {
            "Audio must be finite Float32 PCM [-1,1], up to 60 seconds"
        }
        val env = OrtEnvironment.getEnvironment()
        val state = FloatArray(256)
        val context = FloatArray(64)
        val scores = ArrayList<Float>(min(audio.size / 512, 1875))
        for (frame in 0 until audio.size / 512) {
            val features = FloatArray(576)
            System.arraycopy(context, 0, features, 0, 64)
            System.arraycopy(audio, frame * 512, features, 64, 512)
            System.arraycopy(features, 512, context, 0, 64)

            val x = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), longArrayOf(1, 576))
            val prevState = OnnxTensor.createTensor(env, FloatBuffer.wrap(state), longArrayOf(2, 1, 128))
            val sampleRate = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(16000L)), longArrayOf())
            try {
                val outputs = active.run(mapOf(
                    "input" to x, "state" to prevState, "sr" to sampleRate,
                ))
                try {
                    val p = (outputs[0] as OnnxTensor).floatBuffer.get(0)
                    require(p.isFinite() && p in 0f..1f) { "Invalid VAD probability" }
                    val stateOut = (outputs[1] as OnnxTensor).floatBuffer
                    require(stateOut.remaining() == 256) { "VAD state shape changed" }
                    stateOut.get(state)
                    scores.add(p)
                } finally {
                    outputs.close()
                }
            } finally {
                x.close()
                prevState.close()
                sampleRate.close()
            }
        }
        return mapOf(
            "modelId" to "TAI-002",
            "probabilities" to scores,
            "speechFrames" to scores.count { it >= 0.5f },
            "frameMilliseconds" to 32,
            "threshold" to 0.5f,
            "remainderSamples" to audio.size % 512,
            "scope" to "original_silero_16khz_cpu_onnx",
        )
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel?.setMethodCallHandler(null)
        channel = null
        worker.execute {
            session?.close()
            session = null
        }
    }
}
