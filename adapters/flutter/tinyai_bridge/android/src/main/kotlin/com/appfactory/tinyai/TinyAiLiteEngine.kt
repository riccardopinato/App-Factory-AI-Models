package com.appfactory.tinyai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Genuine original-source LiteRT image adapter. E3 evidence is Linux-scoped:
 * no claim of Android E4 until inference is tested on physical hardware.
 */
internal class TinyAiLiteEngine(private val context: Context) : AutoCloseable {
    private val catalog = mapOf(
        "TAI-003" to Pair(
            2952376,
            "6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e",
        ),
        "TAI-044" to Pair(
            1006324,
            "e993b00474b75da6b424da30bc1e548305b397ea43a8facf20365c06165123ab",
        ),
        "TAI-008" to Pair(
            3577952,
            "51e8256b05665529f8836fe6e8eeed41b2fc75a900d8eebda338d70a6726f8da",
        ),
        "TAI-047" to Pair(
            2894840,
            "cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105",
        ),
    )
    private var interpreter: Interpreter? = null
    private var modelId: String? = null
    private var modelBuffer: ByteBuffer? = null

    fun supports(id: String) = catalog.containsKey(id)

    @Synchronized
    fun open(modelId: String, path: String): Map<String, Any> {
        val root = context.filesDir.canonicalFile
        val file = File(path).canonicalFile
        require(file.isFile && file.path.startsWith(root.path + File.separator)) {
            "Only app-private filesDir model files are accepted"
        }
        return openBytes(modelId, file.readBytes())
    }

    @Synchronized
    fun openBytes(id: String, data: ByteArray): Map<String, Any> {
        val source = catalog[id] ?: throw IllegalArgumentException("Unknown LiteRT E3 ID")
        require(data.size == source.first) { "Unexpected publisher model byte count" }
        val sha = MessageDigest.getInstance("SHA-256")
            .digest(data).joinToString("") { "%02x".format(it) }
        require(sha == source.second) { "Publisher model SHA-256 mismatch" }
        val direct = ByteBuffer.allocateDirect(data.size).order(ByteOrder.nativeOrder())
        direct.put(data)
        direct.rewind()
        val newInterpreter = Interpreter(direct, Interpreter.Options().setNumThreads(2))
        try {
            val shape = newInterpreter.getInputTensor(0).shape().toList()
            val out = newInterpreter.getOutputTensor(0).shape().toList()
            when (id) {
                "TAI-003" -> {
                    require(shape == listOf(1, 3, 224, 224) &&
                        newInterpreter.getInputTensor(0).dataType() == DataType.FLOAT32 &&
                        out.size == 2 && out[0] == 1 && out[1] in 1000..1001 &&
                        newInterpreter.getOutputTensor(0).dataType() == DataType.INT8) {
                        "Original Arm MobileNetV3 input/output contract changed"
                    }
                }
                "TAI-044" -> {
                    require(shape == listOf(1, 513, 513, 3) &&
                        out == listOf(1, 513, 513, 21)) {
                        "Original DeepLabV3 VOC 21-class tensor contract changed"
                    }
                }
                "TAI-008" -> {
                    require(shape == listOf(1, 224, 224, 3) &&
                        newInterpreter.getInputTensor(0).dataType() == DataType.UINT8) {
                        "MobileNetV2 source input contract changed"
                    }
                    require(out.size == 2 && out[0] == 1 && out[1] in 1000..1001 &&
                        newInterpreter.getOutputTensor(0).dataType() == DataType.UINT8) {
                        "MobileNetV2 source output contract changed"
                    }
                }
                "TAI-047" -> {
                    require(shape == listOf(1, 192, 192, 3) &&
                        newInterpreter.getInputTensor(0).dataType() == DataType.UINT8 &&
                        out == listOf(1, 1, 17, 3) &&
                        newInterpreter.getOutputTensor(0).dataType() == DataType.FLOAT32) {
                        "MoveNet source tensor contract changed"
                    }
                }
            }
        } catch (e: Exception) {
            newInterpreter.close()
            throw e
        }
        close()
        interpreter = newInterpreter
        modelId = id
        modelBuffer = direct
        return mapOf(
            "modelId" to id, "sourceSha256" to sha, "runtime" to "TensorFlow Lite CPU",
        )
    }

    private fun decode(bytes: ByteArray): Bitmap {
        require(bytes.isNotEmpty() && bytes.size <= 15_000_000) { "Encoded image too large" }
        val options = BitmapFactory.Options().also { it.inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
        require(options.outWidth in 1..4096 && options.outHeight in 1..4096 &&
            options.outWidth.toLong() * options.outHeight <= 8_000_000L) {
            "Invalid image or more than 8 megapixels"
        }
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            ?: throw IllegalArgumentException("Image decode failure")
    }

    /** Mirrors ImageOps.fit center-crop used in the original pinned TAI-008 proof. */
    private fun cropAndResize(img: Bitmap, size: Int): Bitmap {
        val side = min(img.width, img.height)
        val crop = Bitmap.createBitmap(img, (img.width - side) / 2,
            (img.height - side) / 2, side, side)
        val resized = Bitmap.createScaledBitmap(crop, size, size, true)
        if (crop !== resized) crop.recycle()
        return resized
    }

    /** Mirrors original MoveNet resize-with-pad: black background, centered RGB. */
    private fun resizeWithPad(img: Bitmap, size: Int): Bitmap {
        val scale = min(size.toFloat() / img.width, size.toFloat() / img.height)
        val width = (img.width * scale).roundToInt().coerceIn(1, size)
        val height = (img.height * scale).roundToInt().coerceIn(1, size)
        val scaled = Bitmap.createScaledBitmap(img, width, height, true)
        val output = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(output)
        canvas.drawColor(android.graphics.Color.BLACK)
        canvas.drawBitmap(scaled, ((size - width) / 2).toFloat(),
            ((size - height) / 2).toFloat(), null)
        if (scaled !== img) scaled.recycle()
        return output
    }

    private fun torchvisionImageInput(img: Bitmap): ByteBuffer {
        val scale = 232.0f / min(img.width, img.height)
        val width = (img.width * scale).roundToInt().coerceAtLeast(224)
        val height = (img.height * scale).roundToInt().coerceAtLeast(224)
        val resized = Bitmap.createScaledBitmap(img, width, height, true)
        val crop = Bitmap.createBitmap(resized, (width - 224) / 2,
            (height - 224) / 2, 224, 224)
        if (resized !== img && resized !== crop) resized.recycle()
        try {
            val pixels = IntArray(224 * 224)
            crop.getPixels(pixels, 0, 224, 0, 0, 224, 224)
            val output = ByteBuffer.allocateDirect(3 * 224 * 224 * 4)
                .order(ByteOrder.nativeOrder())
            val mean = floatArrayOf(.485f, .456f, .406f)
            val std = floatArrayOf(.229f, .224f, .225f)
            for (channel in 0..2) {
                val shift = 16 - 8 * channel
                for (p in pixels) {
                    val component = ((p shr shift) and 255) / 255.0f
                    output.putFloat((component - mean[channel]) / std[channel])
                }
            }
            output.rewind()
            return output
        } finally { crop.recycle() }
    }

    private fun segmentationInput(bitmap: Bitmap, runtime: Interpreter): ByteBuffer {
        val scaled = Bitmap.createScaledBitmap(bitmap, 513, 513, true)
        try {
            val pixels = IntArray(513 * 513)
            scaled.getPixels(pixels, 0, 513, 0, 0, 513, 513)
            val tensor = runtime.getInputTensor(0)
            val dtype = tensor.dataType()
            val quant = tensor.quantizationParams()
            val out = ByteBuffer.allocateDirect(tensor.numBytes()).order(ByteOrder.nativeOrder())
            for (p in pixels) {
                for (shift in intArrayOf(16, 8, 0)) {
                    val normalized = (((p shr shift) and 255) / 127.5f) - 1f
                    when (dtype) {
                        DataType.FLOAT32 -> out.putFloat(normalized)
                        DataType.INT8, DataType.UINT8 -> {
                            require(quant.scale > 0) { "Invalid DeepLab quantization" }
                            val q = (normalized / quant.scale + quant.zeroPoint).roundToInt()
                            val lo = if (dtype == DataType.INT8) -128 else 0
                            val hi = if (dtype == DataType.INT8) 127 else 255
                            out.put(q.coerceIn(lo, hi).toByte())
                        }
                        else -> throw IllegalStateException("Unsupported DeepLabV3 input dtype")
                    }
                }
            }
            out.rewind()
            return out
        } finally { if (scaled !== bitmap) scaled.recycle() }
    }

    private fun rgbBytes(bitmap: Bitmap): ByteBuffer {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val input = ByteBuffer.allocateDirect(bitmap.width * bitmap.height * 3)
            .order(ByteOrder.nativeOrder())
        pixels.forEach { p ->
            input.put(((p shr 16) and 255).toByte())
            input.put(((p shr 8) and 255).toByte())
            input.put((p and 255).toByte())
        }
        input.rewind()
        return input
    }

    @Synchronized
    fun inferImage(bytes: ByteArray): Map<String, Any> {
        val active = interpreter ?: throw IllegalStateException("Call open first")
        val id = modelId ?: throw IllegalStateException("Missing active model ID")
        val inputImage = decode(bytes)
        try {
            return when (id) {
                "TAI-003" -> {
                    val input = torchvisionImageInput(inputImage)
                    val outputTensor = active.getOutputTensor(0)
                    val output = Array(1) { ByteArray(outputTensor.shape()[1]) }
                    active.run(input, output)
                    val score = output[0]
                    val top = score.indices.sortedByDescending { score[it].toInt() }.take(5)
                    val q = outputTensor.quantizationParams()
                    mapOf("modelId" to id, "data" to mapOf(
                        "top5" to top.map { k ->
                            mapOf("index" to k, "score" to
                                (score[k].toInt() - q.zeroPoint) * q.scale)
                        },
                        "normalization" to "torchvision_ImageNet_RGB_NCHW",
                    ))
                }
                "TAI-044" -> {
                    val input = segmentationInput(inputImage, active)
                    val outputTensor = active.getOutputTensor(0)
                    val output = ByteBuffer.allocateDirect(outputTensor.numBytes())
                        .order(ByteOrder.nativeOrder())
                    active.run(input, output)
                    output.rewind()
                    val dtype = outputTensor.dataType()
                    val quant = outputTensor.quantizationParams()
                    val classes = ByteArray(513 * 513)
                    for (i in classes.indices) {
                        var winner = 0
                        var best = Float.NEGATIVE_INFINITY
                        for (cls in 0..20) {
                            val flatIndex = i * 21 + cls
                            val value = when (dtype) {
                                DataType.FLOAT32 -> output.getFloat(flatIndex * 4)
                                DataType.INT8 -> {
                                    (output.get(flatIndex).toInt() - quant.zeroPoint) * quant.scale
                                }
                                DataType.UINT8 -> {
                                    ((output.get(flatIndex).toInt() and 255) - quant.zeroPoint) * quant.scale
                                }
                                else -> throw IllegalStateException("DeepLab output not supported")
                            }
                            require(value.isFinite()) { "Nonfinite segmentation logits" }
                            if (value > best) { best = value; winner = cls }
                        }
                        classes[i] = winner.toByte()
                    }
                    mapOf("modelId" to id, "data" to mapOf(
                        "maskWidth" to 513, "maskHeight" to 513,
                        "categoryMask" to classes,
                        "classes" to 21,
                        "sourceLabels" to "PASCAL_VOC2007",
                    ))
                }
                "TAI-008" -> {
                    val transformed = cropAndResize(inputImage, 224)
                    try {
                        val input = rgbBytes(transformed)
                        val length = active.getOutputTensor(0).shape()[1]
                        val output = Array(1) { ByteArray(length) }
                        active.run(input, output)
                        val sorted = output[0].indices
                            .sortedByDescending { output[0][it].toInt() and 0xff }
                            .take(5)
                        mapOf(
                            "modelId" to id,
                            "data" to mapOf(
                                "top5" to sorted.map { k -> mapOf(
                                    "index" to k,
                                    "quantizedScore" to (output[0][k].toInt() and 0xff),
                                ) },
                                "labelMapRequired" to "imagenet_labels.txt",
                            ),
                        )
                    } finally { transformed.recycle() }
                }
                "TAI-047" -> {
                    val transformed = resizeWithPad(inputImage, 192)
                    try {
                        val input = rgbBytes(transformed)
                        val output = Array(1) { Array(1) { Array(17) { FloatArray(3) } } }
                        active.run(input, output)
                        // Model order: y, x, confidence. Preserve geometry and source semantics.
                        val points = output[0][0].mapIndexed { index, p ->
                            require(p.all { it.isFinite() }) { "Non-finite MoveNet landmark" }
                            mapOf("index" to index, "y" to p[0],
                                "x" to p[1], "confidence" to p[2])
                        }
                        mapOf("modelId" to id, "data" to mapOf(
                            "keypoints" to points,
                            "coordinateSpace" to "letterboxed_192x192",
                        ))
                    } finally { transformed.recycle() }
                }
                else -> throw IllegalStateException("No image operation for model")
            }
        } finally { inputImage.recycle() }
    }

    @Synchronized
    override fun close() {
        interpreter?.close()
        interpreter = null
        modelId = null
        modelBuffer = null
    }
}
