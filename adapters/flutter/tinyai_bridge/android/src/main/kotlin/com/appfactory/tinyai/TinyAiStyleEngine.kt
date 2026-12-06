package com.appfactory.tinyai

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter

/**
 * Original two-stage Google Magenta TAI-052 style transfer.
 * Prediction 256x256 style image -> 100-dimensional style bottleneck;
 * Transfer 384x384 content + bottleneck -> RGB float output.
 * Check actual tensors at runtime, never assume an arbitrary Lite model works.
 */
internal class TinyAiStyleEngine : AutoCloseable {
    private val source = listOf(
        Triple(2828838,
            "af6ad4b2e7aeba0675f32636082ab915ced5375229a3f8aff7e714c6213f5ed2",
            "prediction"),
        Triple(284398,
            "7a1550643cf034a4d813c0aa276976cd15da4141b4f1ec3631db1d0d9c8e2cd1",
            "transfer"),
    )
    private var prediction: Interpreter? = null
    private var transfer: Interpreter? = null
    private var retained: List<ByteBuffer> = emptyList()

    private fun verified(bytes: ByteArray, index: Int): ByteBuffer {
        require(bytes.size == source[index].first) { "Original TAI-052 source size differs" }
        val sha = MessageDigest.getInstance("SHA-256")
            .digest(bytes).joinToString("") { "%02x".format(it) }
        require(sha == source[index].second) { "TAI-052 source SHA-256 mismatch" }
        return ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).also {
            it.put(bytes)
            it.rewind()
        }
    }

    @Synchronized
    fun open(predictionBytes: ByteArray, transferBytes: ByteArray): Map<String, Any> {
        val buffers = listOf(verified(predictionBytes, 0), verified(transferBytes, 1))
        val options = Interpreter.Options().setNumThreads(2)
        val pred = Interpreter(buffers[0], options)
        try {
            val trans = Interpreter(buffers[1], options)
            try {
                require(pred.inputTensorCount == 1 && pred.outputTensorCount == 1) {
                    "Unexpected style prediction tensor count"
                }
                require(trans.inputTensorCount == 2 && trans.outputTensorCount == 1) {
                    "Unexpected style transfer tensor count"
                }
                require(pred.getInputTensor(0).shape().contentEquals(intArrayOf(1,256,256,3))) {
                    "Unexpected style prediction input"
                }
                require(trans.getInputTensor(0).shape().contentEquals(intArrayOf(1,384,384,3))) {
                    "Unexpected style transfer RGB input"
                }
                val bottle = pred.getOutputTensor(0).shape()
                require(trans.getInputTensor(1).shape().contentEquals(bottle)) {
                    "Style bottleneck shape is incompatible"
                }
                require(trans.getOutputTensor(0).shape().contentEquals(intArrayOf(1,384,384,3))) {
                    "Unexpected styled image output"
                }
                for (tensor in listOf(
                    pred.getInputTensor(0), pred.getOutputTensor(0),
                    trans.getInputTensor(0), trans.getInputTensor(1),
                    trans.getOutputTensor(0),
                )) require(tensor.dataType() == DataType.FLOAT32) {
                    "Original Magenta source requires float32 tensor interface"
                }
                close()
                prediction = pred
                transfer = trans
                retained = buffers
                return mapOf(
                    "modelId" to "TAI-052",
                    "modelFilesVerified" to 2,
                    "packBytes" to (source[0].first + source[1].first),
                    "runtime" to "Android TensorFlow Lite CPU",
                )
            } catch (e: Exception) {
                trans.close()
                throw e
            }
        } catch (e: Exception) {
            pred.close()
            throw e
        }
    }

    private fun rgb(imageBytes: ByteArray, size: Int): ByteBuffer {
        require(imageBytes.isNotEmpty() && imageBytes.size <= 12_000_000) {
            "Encoded image exceeds 12 MB"
        }
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size, bounds)
        require(bounds.outWidth in 1..4096 && bounds.outHeight in 1..4096 &&
            bounds.outWidth.toLong() * bounds.outHeight <= 8_000_000L) {
            "Image must be valid and at most 8 megapixels"
        }
        val original = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            ?: throw IllegalArgumentException("Invalid JPEG/PNG/WebP bytes")
        try {
            val side = minOf(original.width, original.height)
            val cropped = Bitmap.createBitmap(original, (original.width - side)/2,
                (original.height - side)/2, side, side)
            try {
                val resized = Bitmap.createScaledBitmap(cropped, size, size, true)
                try {
                    val pixels = IntArray(size*size)
                    resized.getPixels(pixels, 0, size, 0, 0, size, size)
                    val input = ByteBuffer.allocateDirect(size*size*3*4)
                        .order(ByteOrder.nativeOrder())
                    for (pixel in pixels) {
                        input.putFloat(((pixel shr 16) and 255)/255f)
                        input.putFloat(((pixel shr 8) and 255)/255f)
                        input.putFloat((pixel and 255)/255f)
                    }
                    input.rewind()
                    return input
                } finally {
                    if (resized !== cropped) resized.recycle()
                }
            } finally { cropped.recycle() }
        } finally { original.recycle() }
    }

    @Synchronized
    fun stylize(contentImage: ByteArray, styleImage: ByteArray): Map<String, Any> {
        val pred = prediction ?: throw IllegalStateException("Open TAI-052 first")
        val trans = transfer ?: throw IllegalStateException("Open TAI-052 first")
        val styleInput = rgb(styleImage, 256)
        val bottleShape = pred.getOutputTensor(0).shape()
        val elements = bottleShape.fold(1) { x, y -> x*y }
        val bottle = ByteBuffer.allocateDirect(elements*4).order(ByteOrder.nativeOrder())
        pred.run(styleInput, bottle)
        bottle.rewind()
        val content = rgb(contentImage, 384)
        val output = ByteBuffer.allocateDirect(384*384*3*4).order(ByteOrder.nativeOrder())
        trans.runForMultipleInputsOutputs(arrayOf(content, bottle), mutableMapOf<Int, Any>(0 to output))
        output.rewind()
        val pixels = IntArray(384*384)
        var min = 1f
        var max = 0f
        for (i in pixels.indices) {
            fun channel(): Int {
                val value = output.float
                require(value.isFinite()) { "Style output contains nonfinite values" }
                min = minOf(min, value)
                max = maxOf(max, value)
                return (value.coerceIn(0f,1f)*255f).toInt().coerceIn(0,255)
            }
            val r = channel()
            val g = channel()
            val b = channel()
            pixels[i] = (255 shl 24) or (r shl 16) or (g shl 8) or b
        }
        require(max > min && max - min > .01f) { "Style output collapsed" }
        val image = Bitmap.createBitmap(pixels, 384, 384, Bitmap.Config.ARGB_8888)
        return try {
            val stream = ByteArrayOutputStream()
            require(image.compress(Bitmap.CompressFormat.PNG, 100, stream)) { "PNG encoding failed" }
            mapOf(
                "modelId" to "TAI-052",
                "width" to 384, "height" to 384,
                "png" to stream.toByteArray(),
            )
        } finally { image.recycle() }
    }

    @Synchronized
    override fun close() {
        prediction?.close()
        transfer?.close()
        prediction = null
        transfer = null
        retained = emptyList()
    }
}
