package com.appfactory.tinyai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.audio.audioclassifier.AudioClassifier
import com.google.mediapipe.tasks.components.containers.AudioData
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.imageembedder.ImageEmbedder
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/** One CPU task at a time; model must be a SHA-pinned app-private source asset. */
internal class TinyAiEngine(private val context: Context) : AutoCloseable {
    private var currentId: String? = null
    private var task: AutoCloseable? = null
    private var retainedModel: ByteBuffer? = null

    /** Canonical SHA256 of the eight E3 publisher assets, not any arbitrary model. */
    private val sourceSha256 = mapOf(
        "TAI-015" to "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        "TAI-034" to "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf",
        "TAI-035" to "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        "TAI-036" to "bbbb4c51a55a53905af1daec995ca1aae355046f8839bb8c9f5ce9271394bc40",
        "TAI-043" to "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
        "TAI-048" to "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    )
    private val sourceSize = mapOf(
        "TAI-015" to 7819105, "TAI-034" to 4126810,
        "TAI-035" to 229746, "TAI-036" to 4117670,
        "TAI-043" to 249537, "TAI-048" to 5777746,
    )

    /** From Flutter bundled assets; no network, only verified bytes in app-private storage. */
    @Synchronized
    fun openVerifiedBytes(modelId: String, data: ByteArray): Map<String, Any> {
        require(sourceSha256.containsKey(modelId)) { "No verified native adapter for $modelId" }
        require(data.size == sourceSize[modelId]) { "Source asset byte count mismatch" }
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(data).joinToString("") { "%02x".format(it) }
        require(digest == sourceSha256[modelId]) { "Model source SHA-256 mismatch" }
        val modelDirectory = File(context.filesDir, "tinyai-e3")
        require(modelDirectory.isDirectory || modelDirectory.mkdirs()) { "Cannot create model directory" }
        val target = File(modelDirectory, "$modelId.source")
        if (!target.exists() || !target.readBytes().contentEquals(data)) {
            val stage = File.createTempFile("verified-", ".tmp", modelDirectory)
            try {
                stage.writeBytes(data)
                require(stage.renameTo(target)) { "Cannot stage the verified model" }
            } finally { stage.delete() }
        }
        return open(modelId, target.absolutePath)
    }

    @Synchronized
    fun open(modelId: String, modelPath: String): Map<String, Any> {
        require(sourceSha256.containsKey(modelId)) {
            "Only the six proven MediaPipe Tasks source assets are supported. " +
                "TAI-001 fastText JNI and TAI-005 full-range BlazeFace decoder are not implemented."
        }
        // Do not read arbitrary filesystem paths: only files inside this app's private
        // internal storage; the host copies verified source assets into filesDir.
        val root = context.filesDir.canonicalFile
        val file = File(modelPath).canonicalFile
        require(file.isFile && file.path.startsWith(root.path + File.separator)) {
            "modelPath must be an existing app-private file under filesDir"
        }
        val bytes = file.readBytes()
        require(bytes.size == sourceSize[modelId]) { "Source asset byte count mismatch" }
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(bytes).joinToString("") { "%02x".format(it) }
        require(digest == sourceSha256[modelId]) { "Model source SHA-256 mismatch" }
        val direct = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        direct.put(bytes)
        direct.rewind()
        // Only swap the active task after the new task loads successfully.
        val base = BaseOptions.builder()
            .setModelAssetBuffer(direct)
            .setDelegate(Delegate.CPU)
            .build()
        val newTask: AutoCloseable = when (modelId) {
            "TAI-015" -> HandLandmarker.createFromOptions(
                context, HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(base).build())
            "TAI-034" -> AudioClassifier.createFromOptions(
                context, AudioClassifier.AudioClassifierOptions.builder()
                    .setBaseOptions(base).build())
            "TAI-035" -> FaceDetector.createFromOptions(
                context, FaceDetector.FaceDetectorOptions.builder()
                    .setBaseOptions(base).build())
            "TAI-036" -> ImageEmbedder.createFromOptions(
                context, ImageEmbedder.ImageEmbedderOptions.builder()
                    .setBaseOptions(base).setL2Normalize(true).build())
            "TAI-043" -> ImageSegmenter.createFromOptions(
                context, ImageSegmenter.ImageSegmenterOptions.builder()
                    .setBaseOptions(base).setOutputCategoryMask(true)
                    .setOutputConfidenceMasks(false).build())
            "TAI-048" -> PoseLandmarker.createFromOptions(
                context, PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(base).build())
            else -> throw IllegalArgumentException("Unimplemented task")
        }
        task?.close()
        task = newTask
        currentId = modelId
        retainedModel = direct
        return mapOf("modelId" to modelId, "sourceSha256" to digest, "runtime" to "MediaPipe Tasks CPU")
    }

    private fun image(bytes: ByteArray): android.graphics.Bitmap {
        require(bytes.isNotEmpty() && bytes.size <= 15_000_000) { "Image bytes too large" }
        val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
        require(options.outWidth in 1..4096 && options.outHeight in 1..4096 &&
            options.outWidth.toLong() * options.outHeight <= 8_000_000) {
            "Invalid image or >8 megapixels; resize the image before inference"
        }
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            ?: throw IllegalArgumentException("Unsupported image")
        return if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap
            else bitmap.copy(Bitmap.Config.ARGB_8888, false).also { bitmap.recycle() }
    }

    private fun point(x: Float, y: Float, z: Float? = null): Map<String, Float> =
        if (z == null) mapOf("x" to x, "y" to y) else mapOf("x" to x, "y" to y, "z" to z)

    @Synchronized
    fun inferImage(encoded: ByteArray): Map<String, Any> {
        val modelId = currentId ?: throw IllegalStateException("Call open() first")
        require(modelId != "TAI-034") { "Use classifyAudio for TAI-034" }
        val bitmap = image(encoded)
        try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val runtime = task ?: throw IllegalStateException("Model not initialized")
            val result: Any = when (modelId) {
                "TAI-015" -> {
                    val detected = (runtime as HandLandmarker).detect(mpImage)
                    mapOf("hands" to detected.landmarks().map { landmarks ->
                        landmarks.map { point(it.x(), it.y(), it.z()) }
                    })
                }
                "TAI-035" -> {
                    val faces = (runtime as FaceDetector).detect(mpImage)
                    mapOf("faces" to faces.detections().map { face ->
                        val box = face.boundingBox()
                        mapOf("left" to box.left, "top" to box.top,
                              "right" to box.right, "bottom" to box.bottom,
                              "score" to (face.categories().firstOrNull()?.score() ?: 0f))
                    })
                }
                "TAI-036" -> {
                    val embeddings = (runtime as ImageEmbedder).embed(mpImage)
                        .embeddingResult().embeddings()
                    mapOf("embeddings" to embeddings.map { v ->
                        mapOf("headIndex" to v.headIndex(),
                              "values" to v.floatEmbedding().toList())
                    })
                }
                "TAI-043" -> {
                    val segmented = (runtime as ImageSegmenter).segment(mpImage)
                    val mask = segmented.categoryMask().orElseThrow {
                        IllegalStateException("Segmenter produced no category mask")
                    }
                    val buffer = ByteBufferExtractor.extract(mask)
                    val pixels = ByteArray(buffer.remaining())
                    buffer.get(pixels)
                    mapOf("maskWidth" to mask.width, "maskHeight" to mask.height,
                          "categoryMask" to pixels)
                }
                "TAI-048" -> {
                    val posed = (runtime as PoseLandmarker).detect(mpImage)
                    mapOf("poses" to posed.landmarks().map { landmarks ->
                        landmarks.map { point(it.x(), it.y(), it.z()) }
                    })
                }
                else -> throw IllegalStateException("No image task for $modelId")
            }
            return mapOf("modelId" to modelId, "data" to result)
        } finally {
            bitmap.recycle()
        }
    }

    @Synchronized
    fun classifyAudio(samples: FloatArray, sampleRate: Int): Map<String, Any> {
        require(currentId == "TAI-034") { "Open TAI-034 for audio classification" }
        require(sampleRate == 16000) { "YAMNet requires mono 16000 Hz" }
        require(samples.size in 15600..960000 && samples.all { it.isFinite() && it in -1f..1f }) {
            "PCM must be 0.975 to 60 seconds, finite, normalized mono floats"
        }
        val format = AudioData.AudioDataFormat.builder()
            .setNumOfChannels(1).setSampleRate(16000f).build()
        val clip = AudioData.create(format, samples.size)
        clip.load(samples)
        val result = (task as AudioClassifier).classify(clip)
        return mapOf("modelId" to "TAI-034", "windows" to result.classificationResults().map { window ->
            mapOf("timestampMs" to window.timestampMs(),
                  "categories" to window.classifications().flatMap { cl ->
                      cl.categories().map { cat ->
                          mapOf("name" to cat.categoryName(), "score" to cat.score(),
                                "index" to cat.index())
                      }
                  })
        })
    }

    @Synchronized
    override fun close() {
        task?.close()
        task = null
        retainedModel = null
        currentId = null
    }
}
