package dev.kroma.depthdemo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Selectable bundled depth models (all ONNX, run on the phone CPU).
 *
 * - V2 Small: input [1, 3, H, W], output inverse depth [1, H, W]
 * - V3 Small: input [1, 1, 3, H, W] (batch, num_images, C, H, W), output depth [1, 1, H, W] (larger = farther)
 * - V3 Large: same I/O as V3 Small, FP32 weights with external data (model.onnx + model.onnx_data),
 *   which must be copied to filesDir before ONNX Runtime can open it by path.
 *
 * All models are exposed as a 0..1 map with 1 = near, 0 = far.
 */
enum class DepthModel(
    val label: String,
    val chip: String,
    val asset: String,
    /** Non-null when the model uses ONNX external data stored next to the .onnx file in assets. */
    val dataAsset: String?,
    val inputRank: Int,
    val invertDepth: Boolean,
    /** V3 Large emits metric depth with far outliers (sky): stretch with 2..98 percentiles. */
    val percentileStretch: Boolean,
    val note: String,
) {
    V2_SMALL("V2 Small", "V2", "depth_anything_v2_small_int8.onnx", null, 4, false, false, "INT8 · 26 MB · 速度最快"),
    V3_SMALL("V3 Small", "V3", "depth_anything_v3_small_int8.onnx", null, 5, true, false, "INT8 · 28 MB · 轮廓、细节更精细（推荐）"),
    V3_LARGE("V3 Large", "V3L", "v3large/model.onnx", "v3large/model.onnx_data", 5, true, true, "FP32 · 1.3 GB · 最高精度，加载慢、占内存大"),
}

/**
 * Runs the selected Depth Anything model on the phone CPU (ONNX Runtime).
 *
 * Input pixels use ImageNet mean/std, short side scaled to 518 px, sides aligned to multiples of 14.
 * Output is a normalized "nearness" map: 1 = near, 0 = far.
 */
class DepthEstimator(context: Context) {

    private val appContext by lazy { context.applicationContext }

    @Volatile
    private var env: OrtEnvironment? = null
    @Volatile
    private var session: OrtSession? = null
    @Volatile
    private var loadedModel: DepthModel? = null

    class Result(
        val depth: FloatArray,
        val w: Int,
        val h: Int,
        val inputW: Int,
        val inputH: Int,
        val ms: Long,
        val model: DepthModel,
    )

    /** True when the model still needs its (large) asset copied into filesDir on first use. */
    fun needsExtraction(model: DepthModel): Boolean {
        if (model.dataAsset == null) return false
        val dir = extractDir(model)
        val main = File(dir, "model.onnx")
        val data = File(dir, "model.onnx_data")
        return !main.isFile || !data.isFile
    }

    /** Loads the given bundled model, releasing any previously loaded one. */
    @Synchronized
    fun load(model: DepthModel) {
        if (session != null && loadedModel == model) return
        val e = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
        loadedModel = null
        val s = if (model.dataAsset != null) {
            val main = extractModel(model)
            e.createSession(main.absolutePath, opts)
        } else {
            val bytes = appContext.assets.open(model.asset).use { it.readBytes() }
            e.createSession(bytes, opts)
        }
        env = e
        session = s
        loadedModel = model
    }

    /** ONNX Runtime needs a real path for models with external data, so copy both assets to filesDir once. */
    private fun extractModel(model: DepthModel): File {
        val dir = extractDir(model)
        dir.mkdirs()
        val main = File(dir, "model.onnx")
        val data = File(dir, "model.onnx_data")
        copyAsset(model.asset, main)
        copyAsset(model.dataAsset!!, data)
        return main
    }

    private fun extractDir(model: DepthModel): File = File(appContext.filesDir, "models/${model.name.lowercase()}")

    private fun copyAsset(asset: String, dest: File) {
        val expected = try {
            appContext.assets.openFd(asset).use { it.length }
        } catch (_: Exception) {
            -1L
        }
        if (dest.isFile && (expected <= 0 || dest.length() == expected)) return
        val tmp = File(dest.parentFile, dest.name + ".tmp")
        appContext.assets.open(asset).use { input ->
            tmp.outputStream().use { out -> input.copyTo(out, 1 shl 16) }
        }
        if (expected > 0 && tmp.length() != expected) {
            tmp.delete()
            throw IllegalStateException("模型复制不完整：$asset")
        }
        if (!tmp.renameTo(dest)) {
            dest.delete()
            if (!tmp.renameTo(dest)) throw IllegalStateException("无法写入模型文件：$asset")
        }
    }

    fun estimate(src: Bitmap, model: DepthModel = DepthModel.V3_SMALL): Result {
        load(model)
        val e = env!!
        val s = session!!

        // short side to 518, both sides rounded to multiples of 14, aspect kept
        val scale = 518f / min(src.width, src.height)
        val inW = align14(src.width * scale)
        val inH = align14(src.height * scale)
        val scaled = if (inW == src.width && inH == src.height) src else Bitmap.createScaledBitmap(src, inW, inH, true)

        val n = inW * inH
        val pixels = IntArray(n)
        scaled.getPixels(pixels, 0, inW, 0, 0, inW, inH)
        if (scaled !== src) scaled.recycle()

        // HWC ARGB ints -> NCHW float, ImageNet normalization
        val input = FloatArray(3 * n)
        val meanR = 0.485f; val meanG = 0.456f; val meanB = 0.406f
        val invStdR = 1f / 0.229f; val invStdG = 1f / 0.224f; val invStdB = 1f / 0.225f
        for (i in 0 until n) {
            val c = pixels[i]
            input[i] = (((c shr 16) and 0xff) / 255f - meanR) * invStdR
            input[n + i] = (((c shr 8) and 0xff) / 255f - meanG) * invStdG
            input[2 * n + i] = ((c and 0xff) / 255f - meanB) * invStdB
        }

        val inName = s.inputNames.first()
        val shape =
            if (model.inputRank == 5) longArrayOf(1, 1, 3, inH.toLong(), inW.toLong())
            else longArrayOf(1, 3, inH.toLong(), inW.toLong())
        val t0 = System.nanoTime()
        val tensor = OnnxTensor.createTensor(e, FloatBuffer.wrap(input), shape)
        val res = if ("predicted_depth" in s.outputNames) {
            s.run(mapOf(inName to tensor), setOf("predicted_depth"))
        } else {
            s.run(mapOf(inName to tensor))
        }
        val out = res[0] as OnnxTensor
        val outShape = out.info.shape
        val outH = outShape[outShape.size - 2].toInt()
        val outW = outShape[outShape.size - 1].toInt()
        val fb = out.floatBuffer
        val raw = FloatArray(fb.remaining())
        fb.get(raw)
        val ms = (System.nanoTime() - t0) / 1_000_000
        res.close()
        tensor.close()

        normalize(raw, model)
        return Result(raw, outW, outH, inW, inH, ms, model)
    }

    /** Converts raw depth to 0..1 nearness (1 = near); bad values -> 0.5. */
    private fun normalize(raw: FloatArray, model: DepthModel) {
        if (model.percentileStretch) {
            // V3 Large outputs metric depth with far outliers (sky). A plain min-max would wash out the
            // foreground, so clip to the 2..98 percentile band before scaling.
            val sorted = raw.filter { it.isFinite() }.toFloatArray()
            if (sorted.isEmpty()) {
                raw.fill(0.5f)
                return
            }
            sorted.sort()
            val lo = sorted[(sorted.size * 0.02f).toInt().coerceIn(0, sorted.size - 1)]
            val hi = sorted[(sorted.size * 0.98f).toInt().coerceIn(0, sorted.size - 1)]
            if (hi - lo < 1e-12f) {
                raw.fill(0.5f)
                return
            }
            val inv = 1f / (hi - lo)
            for (i in raw.indices) {
                val v = raw[i]
                raw[i] = if (v.isFinite()) 1f - ((v - lo) * inv).coerceIn(0f, 1f) else 0.5f
            }
            return
        }
        var mn = Float.POSITIVE_INFINITY
        var mx = Float.NEGATIVE_INFINITY
        for (v in raw) {
            if (v.isFinite()) {
                if (v < mn) mn = v
                if (v > mx) mx = v
            }
        }
        if (!mn.isFinite() || !mx.isFinite() || mx - mn < 1e-12f) {
            raw.fill(0.5f)
            return
        }
        val inv = 1f / (mx - mn)
        if (model.invertDepth) {
            // V3 outputs depth (larger = farther): flip to nearness
            for (i in raw.indices) {
                val v = raw[i]
                raw[i] = if (v.isFinite()) 1f - ((v - mn) * inv).coerceIn(0f, 1f) else 0.5f
            }
        } else {
            for (i in raw.indices) {
                val v = raw[i]
                raw[i] = if (v.isFinite()) ((v - mn) * inv).coerceIn(0f, 1f) else 0.5f
            }
        }
    }

    companion object {
        private fun align14(v: Float): Int {
            val k = (v / 14f).roundToInt().coerceAtLeast(1)
            return k * 14
        }
    }
}
