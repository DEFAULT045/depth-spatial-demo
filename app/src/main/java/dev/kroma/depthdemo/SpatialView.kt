package dev.kroma.depthdemo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Shader
import android.util.AttributeSet
import android.view.Choreographer
import android.view.MotionEvent
import android.view.View
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Shows a photo, optionally as a 2.5D "spatial" image:
 * a 24x24 mesh is displaced according to the depth map and dragged tilt,
 * plus a directional glass highlight. No GPU shaders, just drawBitmapMesh.
 */
class SpatialView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    var spatial: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    private var bmp: Bitmap? = null
    private var depth: FloatArray? = null
    private var dw = 0
    private var dh = 0

    private var tiltX = 0f
    private var tiltY = 0f
    private var targetX = 0f
    private var targetY = 0f
    private var dragging = false
    private var sensorMode = false
    private var downX = 0f
    private var downY = 0f
    private var startTX = 0f
    private var startTY = 0f
    private var animating = false

    private val meshN = 24
    private val verts = FloatArray((meshN + 1) * (meshN + 1) * 2)
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val coverMatrix = Matrix()

    private val frameCb = Choreographer.FrameCallback {
        animating = false
        val nx = tiltX + (targetX - tiltX) * 0.22f
        val ny = tiltY + (targetY - tiltY) * 0.22f
        val dx = targetX - nx
        val dy = targetY - ny
        tiltX = nx
        tiltY = ny
        invalidate()
        if (dx > 0.0005f || dx < -0.0005f || dy > 0.0005f || dy < -0.0005f) kick()
    }

    fun setImage(bitmap: Bitmap?) {
        bmp = bitmap
        tiltX = 0f; tiltY = 0f; targetX = 0f; targetY = 0f
        invalidate()
    }

    fun setDepth(depth: FloatArray?, w: Int, h: Int) {
        this.depth = depth
        dw = w
        dh = h
        tiltX = 0f; tiltY = 0f; targetX = 0f; targetY = 0f
        invalidate()
    }

    /** Feeds phone-tilt values (-1..1) from the accelerometer; ignored while the finger drags. */
    fun setSensorTilt(x: Float, y: Float) {
        if (!sensorMode || dragging) return
        targetX = x.coerceIn(-1f, 1f)
        targetY = y.coerceIn(-1f, 1f)
        kick()
    }

    fun setSensorMode(on: Boolean) {
        if (sensorMode == on) return
        sensorMode = on
        if (!on) {
            targetX = 0f
            targetY = 0f
            kick()
        }
    }

    private fun kick() {
        if (!animating) {
            animating = true
            Choreographer.getInstance().postFrameCallback(frameCb)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!spatial || bmp == null) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                dragging = true
                downX = event.x
                downY = event.y
                startTX = targetX
                startTY = targetY
                parent?.requestDisallowInterceptTouchEvent(true)
            }
            MotionEvent.ACTION_MOVE -> {
                val range = (0.30f * min(width, height)).coerceAtLeast(1f)
                targetX = (startTX + (event.x - downX) / range).coerceIn(-1f, 1f)
                targetY = (startTY + (event.y - downY) / range).coerceIn(-1f, 1f)
                kick()
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                dragging = false
                if (!sensorMode) {
                    targetX = 0f
                    targetY = 0f
                }
                kick()
                parent?.requestDisallowInterceptTouchEvent(false)
            }
            else -> return false
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        val b = bmp ?: return
        val d = depth
        if (!spatial || d == null) {
            drawCover(canvas, b)
            return
        }
        if (width <= 0 || height <= 0) return
        drawMesh(canvas, b, d, dw, dh)
        drawGlow(canvas, tiltX, tiltY)
    }

    private fun drawCover(canvas: Canvas, b: Bitmap) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val scale = max(vw / b.width, vh / b.height)
        coverMatrix.reset()
        coverMatrix.setScale(scale, scale)
        coverMatrix.postTranslate((vw - b.width * scale) / 2f, (vh - b.height * scale) / 2f)
        canvas.drawBitmap(b, coverMatrix, null)
    }

    private fun drawMesh(canvas: Canvas, b: Bitmap, d: FloatArray, dw: Int, dh: Int) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val iw = b.width.toFloat()
        val ih = b.height.toFloat()

        // draw the photo over a rect expanded by a margin so parallax never exposes an edge
        val margin = max(2f, 0.062f * min(vw, vh))
        val rw = vw + 2f * margin
        val rh = vh + 2f * margin
        val scale = max(rw / iw, rh / ih)
        val dispW = iw * scale
        val dispH = ih * scale
        val offX = -margin + (rw - dispW) / 2f
        val offY = -margin + (rh - dispH) / 2f

        val tx = tiltX
        val ty = tiltY
        val amp = 0.075f * min(vw, vh)
        val drift = 0.03f * min(vw, vh)
        val n = meshN
        var idx = 0
        val moving = tx != 0f || ty != 0f
        for (j in 0..n) {
            val v = j.toFloat() / n
            val ev = smooth01(v / 0.18f) * smooth01((1f - v) / 0.18f)
            for (i in 0..n) {
                val u = i.toFloat() / n
                var x = offX + u * dispW
                var y = offY + v * dispH
                if (moving) {
                    val dd = sampleDepth(d, dw, dh, u, v)
                    val e = ev * smooth01(u / 0.18f) * smooth01((1f - u) / 0.18f)
                    val disp = (dd - 0.5f) * e
                    x += tx * (disp * amp + drift)
                    y += ty * (disp * amp + drift)
                }
                verts[idx++] = x
                verts[idx++] = y
            }
        }
        canvas.drawBitmapMesh(b, n, n, verts, 0, null, 0, null)
    }

    private fun drawGlow(canvas: Canvas, tx: Float, ty: Float) {
        val mag = hypot(tx.toDouble(), ty.toDouble()).toFloat()
        if (mag < 0.025f) return
        val vw = width.toFloat()
        val vh = height.toFloat()
        val cx = vw / 2f
        val cy = vh / 2f
        val r = max(vw, vh) * 0.75f
        val nx = tx / mag
        val ny = ty / mag
        val a = (min(1f, mag) * 0.55f * 255f).toInt().coerceIn(0, 255)
        glowPaint.shader = LinearGradient(
            cx - nx * r, cy - ny * r, cx + nx * r, cy + ny * r,
            intArrayOf(Color.TRANSPARENT, Color.argb(a, 255, 255, 255), Color.TRANSPARENT),
            floatArrayOf(0f, 0.5f, 1f),
            Shader.TileMode.CLAMP,
        )
        canvas.drawRect(0f, 0f, vw, vh, glowPaint)
    }

    private fun sampleDepth(d: FloatArray, w: Int, h: Int, u: Float, v: Float): Float {
        val fx = u.coerceIn(0f, 1f) * (w - 1)
        val fy = v.coerceIn(0f, 1f) * (h - 1)
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = if (x0 + 1 < w) x0 + 1 else x0
        val y1 = if (y0 + 1 < h) y0 + 1 else y0
        val ax = fx - x0
        val ay = fy - y0
        val p00 = d[y0 * w + x0]
        val p10 = d[y0 * w + x1]
        val p01 = d[y1 * w + x0]
        val p11 = d[y1 * w + x1]
        return (p00 * (1f - ax) + p10 * ax) * (1f - ay) + (p01 * (1f - ax) + p11 * ax) * ay
    }

    private fun smooth01(t: Float): Float {
        val x = t.coerceIn(0f, 1f)
        return x * x * (3f - 2f * x)
    }
}
