package dev.kroma.depthdemo

import android.app.Activity
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Minimal demo: pick a phone photo, run Depth Anything V2/V3 Small (bundled, offline,
 * ONNX Runtime CPU) to get a depth map, then show a drag-driven 2.5D parallax view.
 */
class MainActivity : Activity() {

    companion object {
        private const val REQ_PICK = 41
        private const val MODE_ORIGINAL = 0
        private const val MODE_SPATIAL = 1
        private const val MODE_DEPTH = 2

        private const val BG = 0xFF0F1115.toInt()
        private const val PANEL = 0xFF171C26.toInt()
        private const val ACCENT = 0xFF6FD3FF.toInt()
        private const val TEXT = 0xFFE8ECF2.toInt()
        private const val MUTED = 0xFF8A93A3.toInt()
        private const val DARK = 0xFF0F1115.toInt()
        private const val DISABLED = 0xFF2A323F.toInt()
    }

    private lateinit var spatialView: SpatialView
    private lateinit var depthView: ImageView
    private lateinit var hint: TextView
    private lateinit var info: TextView
    private lateinit var progress: ProgressBar
    private lateinit var tabOriginal: TextView
    private lateinit var tabSpatial: TextView
    private lateinit var tabDepth: TextView
    private lateinit var pickBtn: Button
    private lateinit var saveBtn: Button
    private lateinit var sensorChip: TextView
    private lateinit var modelChip: TextView
    private lateinit var subtitle: TextView

    private var sensorOn = false

    private val sensorListener = object : SensorEventListener {
        private var fx = 0f
        private var fy = 0f

        override fun onSensorChanged(event: SensorEvent) {
            // device upright (portrait): ax = left/right tilt, az = top toward/away; leave ~0.35g for full tilt
            val g = SensorManager.GRAVITY_EARTH
            val tx = (-event.values[0] / g / 0.35f).coerceIn(-1f, 1f)
            val ty = (event.values[2] / g / 0.35f).coerceIn(-1f, 1f)
            fx += (tx - fx) * 0.18f
            fy += (ty - fy) * 0.18f
            spatialView.setSensorTilt(fx, fy)
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private val io = Executors.newSingleThreadExecutor()
    // lazy: must not touch applicationContext during Activity field initialization (before attach)
    private val estimator by lazy { DepthEstimator(applicationContext) }

    private var mode = MODE_ORIGINAL
    private var hasDepth = false
    private var busy = false
    private var currentBitmap: Bitmap? = null
    private var depthBitmap: Bitmap? = null
    private var currentModel = DepthModel.V3_SMALL

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        currentModel = runCatching {
            DepthModel.valueOf(getSharedPreferences("settings", MODE_PRIVATE)
                .getString("depth_model", DepthModel.V3_SMALL.name)!!)
        }.getOrDefault(DepthModel.V3_SMALL)

        val root = buildUi()
        setContentView(root)

        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        updateTabs()

        // warm the model up on the worker thread; estimate() also loads lazily if needed
        val warmModel = currentModel
        io.execute {
            try {
                estimator.load(warmModel)
                runOnUiThread {
                    if (!isDestroyed && currentBitmap == null && !busy) {
                        setStatus("模型已就绪（${warmModel.label} · 离线）· 选择照片开始")
                    }
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    if (!isDestroyed) setStatus("模型加载失败：${t.message ?: t.javaClass.simpleName}")
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (sensorOn) {
            val sm = getSystemService(SensorManager::class.java)
            val accel = sm?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
            if (sm != null && accel != null) sm.registerListener(sensorListener, accel, SensorManager.SENSOR_DELAY_UI)
        }
    }

    override fun onPause() {
        super.onPause()
        if (sensorOn) getSystemService(SensorManager::class.java)?.unregisterListener(sensorListener)
    }

    override fun onDestroy() {
        super.onDestroy()
        if (sensorOn) getSystemService(SensorManager::class.java)?.unregisterListener(sensorListener)
        io.shutdownNow()
    }

    private fun dp(v: Float): Int = (v * resources.displayMetrics.density + 0.5f).toInt()

    private fun buildUi(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(BG)
            fitsSystemWindows = false
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(12f), dp(16f), dp(4f))
        }
        header.addView(TextView(this).apply {
            text = "Depth Spatial Demo"
            textSize = 19f
            setTextColor(TEXT)
            typeface = Typeface.DEFAULT_BOLD
        })
        subtitle = TextView(this).apply {
            text = "${currentModel.label} · 本地离线深度估计"
            textSize = 11.5f
            setTextColor(MUTED)
            setPadding(0, dp(2f), 0, 0)
        }
        header.addView(subtitle)
        root.addView(header)

        val preview = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            setBackgroundColor(Color.BLACK)
        }
        spatialView = SpatialView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        depthView = ImageView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(Color.BLACK)
            visibility = View.GONE
        }
        hint = TextView(this).apply {
            text = "选择一张照片\n本地生成深度图与 2.5D 空间视差"
            gravity = Gravity.CENTER
            setTextColor(MUTED)
            textSize = 14f
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER
            )
        }
        progress = ProgressBar(this, null, android.R.attr.progressBarStyleLarge).apply {
            indeterminateTintList = ColorStateList.valueOf(ACCENT)
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER
            )
        }
        preview.addView(spatialView)
        preview.addView(depthView)
        preview.addView(hint)
        preview.addView(progress)
        sensorChip = TextView(this).apply {
            text = "感应倾斜"
            textSize = 12f
            gravity = Gravity.CENTER
            setPadding(dp(10f), dp(6f), dp(10f), dp(6f))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP or Gravity.END
            ).apply { setMargins(0, dp(10f), dp(10f), 0) }
            setOnClickListener { toggleSensor() }
        }
        preview.addView(sensorChip)
        modelChip = TextView(this).apply {
            text = "模型 ${currentModel.chip}"
            textSize = 12f
            gravity = Gravity.CENTER
            setPadding(dp(10f), dp(6f), dp(10f), dp(6f))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP or Gravity.START
            ).apply { setMargins(dp(10f), dp(10f), 0, 0) }
            setTextColor(TEXT)
            background = GradientDrawable().apply {
                cornerRadius = dp(14f).toFloat()
                setColor(0xCC141B28.toInt())
            }
            setOnClickListener { chooseModel() }
        }
        preview.addView(modelChip)
        root.addView(preview)

        info = TextView(this).apply {
            text = "正在加载模型…"
            textSize = 12f
            setTextColor(MUTED)
            gravity = Gravity.CENTER
            setPadding(dp(16f), dp(6f), dp(16f), dp(2f))
        }
        root.addView(info)

        val tabBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = GradientDrawable().apply {
                cornerRadius = dp(12f).toFloat()
                setColor(PANEL)
            }
            setPadding(dp(4f), dp(4f), dp(4f), dp(4f))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                setMargins(dp(16f), dp(6f), dp(16f), dp(8f))
            }
        }
        tabOriginal = makeTab("原图")
        tabSpatial = makeTab("空间")
        tabDepth = makeTab("深度图")
        tabBar.addView(tabOriginal)
        tabBar.addView(tabSpatial)
        tabBar.addView(tabDepth)
        root.addView(tabBar)

        tabOriginal.setOnClickListener { if (!busy) setMode(MODE_ORIGINAL) }
        tabSpatial.setOnClickListener { if (!busy && hasDepth) setMode(MODE_SPATIAL) }
        tabDepth.setOnClickListener { if (!busy && hasDepth) setMode(MODE_DEPTH) }

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(dp(16f), 0, dp(16f), dp(14f))
        }
        pickBtn = makeButton("选择照片")
        saveBtn = makeButton("保存深度图")
        pickBtn.setOnClickListener { pickImage() }
        saveBtn.setOnClickListener { saveDepth() }
        btnRow.addView(pickBtn, LinearLayout.LayoutParams(0, dp(46f), 1f).apply { setMargins(0, 0, dp(8f), 0) })
        btnRow.addView(saveBtn, LinearLayout.LayoutParams(0, dp(46f), 1f))
        root.addView(btnRow)

        return root
    }

    private fun makeTab(label: String): TextView = TextView(this).apply {
        text = label
        gravity = Gravity.CENTER
        textSize = 14f
        setPadding(0, dp(10f), 0, dp(10f))
        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
    }

    private fun makeButton(label: String): Button = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 14.5f
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(DARK)
        backgroundTintList = ColorStateList(
            arrayOf(intArrayOf(android.R.attr.state_enabled), intArrayOf()),
            intArrayOf(ACCENT, DISABLED),
        )
        stateListAnimator = null
        minHeight = 0
        minWidth = 0
        setPadding(0, 0, 0, 0)
    }

    private fun setStatus(text: String) {
        info.text = text
    }

    private fun toast(text: String) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show()
    }

    private fun setMode(m: Int) {
        mode = m
        val showDepth = m == MODE_DEPTH && hasDepth
        depthView.visibility = if (showDepth) View.VISIBLE else View.GONE
        spatialView.visibility = if (showDepth) View.GONE else View.VISIBLE
        spatialView.spatial = (m == MODE_SPATIAL && hasDepth)
        updateTabs()
    }

    private fun updateTabs() {
        val canDepth = hasDepth && !busy
        styleTab(tabOriginal, mode == MODE_ORIGINAL, enabled = !busy)
        styleTab(tabSpatial, mode == MODE_SPATIAL && hasDepth, enabled = canDepth)
        styleTab(tabDepth, mode == MODE_DEPTH && hasDepth, enabled = canDepth)
        pickBtn.isEnabled = !busy
        saveBtn.isEnabled = hasDepth && !busy
        modelChip.alpha = if (busy) 0.4f else 1f
        if (busy) hint.visibility = View.GONE
        updateSensorChip()
    }

    private fun updateSensorChip() {
        val enabled = hasDepth && !busy
        sensorChip.alpha = if (enabled) 1f else 0.4f
        sensorChip.setTextColor(if (sensorOn) DARK else TEXT)
        sensorChip.background = GradientDrawable().apply {
            cornerRadius = dp(14f).toFloat()
            setColor(if (sensorOn) ACCENT else 0xCC141B28.toInt())
        }
    }

    private fun toggleSensor() {
        if (!hasDepth || busy) return
        val sm = getSystemService(SensorManager::class.java) ?: return
        val accel = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        if (!sensorOn && accel == null) {
            toast("此设备没有加速度传感器")
            return
        }
        sensorOn = !sensorOn
        if (sensorOn) {
            sm.registerListener(sensorListener, accel, SensorManager.SENSOR_DELAY_UI)
            if (mode != MODE_SPATIAL) setMode(MODE_SPATIAL)
        } else {
            sm.unregisterListener(sensorListener)
        }
        spatialView.setSensorMode(sensorOn)
        updateSensorChip()
    }

    private fun styleTab(v: TextView, selected: Boolean, enabled: Boolean) {
        v.alpha = if (enabled) 1f else 0.35f
        v.setTextColor(
            when {
                selected -> DARK
                enabled -> TEXT
                else -> MUTED
            }
        )
        v.background = GradientDrawable().apply {
            cornerRadius = dp(9f).toFloat()
            setColor(if (selected) ACCENT else Color.TRANSPARENT)
        }
    }

    private fun setBusy(b: Boolean) {
        busy = b
        progress.visibility = if (b) View.VISIBLE else View.GONE
        updateTabs()
    }

    private fun pickImage() {
        val candidates = ArrayList<Intent>()
        if (Build.VERSION.SDK_INT >= 33) {
            candidates.add(Intent(MediaStore.ACTION_PICK_IMAGES).apply { type = "image/*" })
        }
        candidates.add(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "image/*"
        })
        for (intent in candidates) {
            try {
                startActivityForResult(intent, REQ_PICK)
                return
            } catch (_: Exception) {
                // try the next picker
            }
        }
        toast("没有可用的图片选择器")
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_PICK && resultCode == RESULT_OK) {
            val uri = data?.data ?: return
            startWork(uri)
        }
    }

    private fun startWork(uri: Uri) {
        setBusy(true)
        setStatus("正在读取照片…")
        io.execute {
            try {
                val bmp = loadBitmap(uri)
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    currentBitmap = bmp
                    depthBitmap = null
                    hasDepth = false
                    spatialView.setDepth(null, 0, 0)
                    spatialView.setImage(bmp)
                    depthView.setImageDrawable(null)
                    hint.visibility = View.GONE
                    setMode(MODE_ORIGINAL)
                    setStatus("正在推理（${currentModel.label}）…")
                    updateTabs()
                }
                estimateAndShow(bmp)
            } catch (t: Throwable) {
                fail(t)
            }
        }
    }

    /** Runs depth estimation for [bmp] on the worker thread, then shows the depth + spatial tabs. */
    private fun estimateAndShow(bmp: Bitmap) {
        val model = currentModel
        val r = estimator.estimate(bmp, model)
        val dBmp = depthToBitmap(r)
        runOnUiThread {
            if (isDestroyed) return@runOnUiThread
            depthBitmap = dBmp
            hasDepth = true
            depthView.setImageBitmap(dBmp)
            spatialView.setDepth(r.depth, r.w, r.h)
            setMode(MODE_SPATIAL)
            setStatus("完成 · ${model.label} · 推理 ${r.ms} ms · 输入 ${r.inputW}×${r.inputH}")
            setBusy(false)
        }
    }

    private fun fail(t: Throwable) {
        runOnUiThread {
            if (isDestroyed) return@runOnUiThread
            setBusy(false)
            setStatus("失败：${t.message ?: t.javaClass.simpleName}")
        }
    }

    private fun chooseModel() {
        if (busy) return
        val models = DepthModel.values()
        val items = models.map { "${it.label} · ${it.note}" }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("选择深度模型")
            .setSingleChoiceItems(items, models.indexOf(currentModel)) { dialog, which ->
                dialog.dismiss()
                switchModel(models[which])
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun switchModel(target: DepthModel) {
        if (target == currentModel || busy) return
        currentModel = target
        getSharedPreferences("settings", MODE_PRIVATE).edit().putString("depth_model", target.name).apply()
        modelChip.text = "模型 ${target.chip}"
        subtitle.text = "${target.label} · 本地离线深度估计"
        val bmp = currentBitmap
        val firstUse = estimator.needsExtraction(target)
        if (bmp != null) {
            setBusy(true)
            setStatus(
                if (firstUse) "首次使用 ${target.label}：正在复制 1.3 GB 模型到应用目录，请稍候…"
                else "正在切换 ${target.label} 并重新推理…"
            )
            io.execute {
                try {
                    estimateAndShow(bmp)
                } catch (t: Throwable) {
                    fail(t)
                }
            }
        } else {
            setStatus(
                if (firstUse) "首次使用 ${target.label}：正在复制 1.3 GB 模型到应用目录，请稍候…"
                else "正在加载 ${target.label}…"
            )
            io.execute {
                try {
                    estimator.load(target)
                    runOnUiThread {
                        if (!isDestroyed && currentBitmap == null && !busy) {
                            setStatus("模型已就绪（${target.label} · 离线）· 选择照片开始")
                        }
                    }
                } catch (t: Throwable) {
                    fail(t)
                }
            }
        }
    }

    private fun loadBitmap(uri: Uri): Bitmap {
        val cr = contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        cr.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val maxSide = maxOf(bounds.outWidth, bounds.outHeight)
        if (maxSide <= 0) throw IllegalStateException("无法读取图片")
        var sample = 1
        while (maxSide / sample > 1600) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        var bmp = cr.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalStateException("无法解码图片")

        var orientation = ExifInterface.ORIENTATION_NORMAL
        try {
            cr.openInputStream(uri)?.use {
                orientation = ExifInterface(it).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )
            }
        } catch (_: Exception) {
        }
        bmp = applyOrientation(bmp, orientation)
        return bmp
    }

    private fun applyOrientation(b: Bitmap, orientation: Int): Bitmap {
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.setScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.setRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                m.setRotate(180f); m.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                m.setRotate(90f); m.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> m.setRotate(90f)
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                m.setRotate(270f); m.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> m.setRotate(270f)
            else -> return b
        }
        val out = Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true)
        if (out !== b) b.recycle()
        return out
    }

    private fun depthToBitmap(r: DepthEstimator.Result): Bitmap {
        val w = r.w
        val h = r.h
        val px = IntArray(w * h)
        for (i in px.indices) {
            val g = (r.depth[i] * 255f + 0.5f).toInt().coerceIn(0, 255)
            px[i] = 0xff000000.toInt() or (g shl 16) or (g shl 8) or g
        }
        var bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(px, 0, w, 0, 0, w, h)
        val maxSide = maxOf(w, h)
        if (maxSide < 1024) {
            val k = 1024f / maxSide
            val scaled = Bitmap.createScaledBitmap(bmp, (w * k + 0.5f).toInt(), (h * k + 0.5f).toInt(), true)
            bmp.recycle()
            bmp = scaled
        }
        return bmp
    }

    private fun saveDepth() {
        val bmp = depthBitmap ?: return
        setStatus("正在保存深度图…")
        io.execute {
            try {
                val name = "depth_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".png"
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/DepthSpatialDemo")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val resolver = contentResolver
                val item = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: throw IllegalStateException("无法创建相册条目")
                val ok = resolver.openOutputStream(item)?.use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) } ?: false
                if (!ok) throw IllegalStateException("写入失败")
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(item, values, null, null)
                runOnUiThread {
                    if (!isDestroyed) {
                        setStatus("深度图已保存到相册（Pictures/DepthSpatialDemo）")
                        toast("已保存到相册")
                    }
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    if (!isDestroyed) {
                        setStatus("保存失败：${t.message ?: t.javaClass.simpleName}")
                        toast("保存失败")
                    }
                }
            }
        }
    }
}
