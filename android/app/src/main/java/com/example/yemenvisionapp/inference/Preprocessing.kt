package com.example.yemenvisionapp.inference

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import kotlin.math.min
import kotlin.math.roundToInt

data class LetterboxResult(
    val data: FloatArray,
    val scale: Float,
    val padX: Float,
    val padY: Float,
)

/** Image preprocessing shared by the two YOLO detectors and the CRNN reader. */
object Preprocessing {

    /**
     * Resize with preserved aspect ratio, pad to a square with the standard
     * YOLO grey (114), and produce an NCHW RGB float array scaled to [0, 1].
     */
    fun letterbox(bitmap: Bitmap, size: Int): LetterboxResult {
        val scale = min(size.toFloat() / bitmap.width, size.toFloat() / bitmap.height)
        val newW = (bitmap.width * scale).roundToInt().coerceIn(1, size)
        val newH = (bitmap.height * scale).roundToInt().coerceIn(1, size)
        val padX = (size - newW) / 2f
        val padY = (size - newH) / 2f

        val canvasBitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.rgb(114, 114, 114))

        val scaled = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
        canvas.drawBitmap(scaled, padX, padY, Paint(Paint.FILTER_BITMAP_FLAG))
        if (scaled !== bitmap) scaled.recycle()

        val pixels = IntArray(size * size)
        canvasBitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        canvasBitmap.recycle()

        val plane = size * size
        val data = FloatArray(3 * plane)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            data[i] = ((pixel shr 16) and 0xFF) / 255f
            data[plane + i] = ((pixel shr 8) and 0xFF) / 255f
            data[2 * plane + i] = (pixel and 0xFF) / 255f
        }
        return LetterboxResult(data, scale, padX, padY)
    }

    /**
     * The OCR was trained with a plain resize to W x H (aspect ratio is not
     * preserved), RGB, NCHW, scaled to [0, 1].
     */
    fun ocrInput(bitmap: Bitmap, width: Int, height: Int): FloatArray {
        val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)
        val pixels = IntArray(width * height)
        scaled.getPixels(pixels, 0, width, 0, 0, width, height)
        if (scaled !== bitmap) scaled.recycle()

        val plane = width * height
        val data = FloatArray(3 * plane)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            data[i] = ((pixel shr 16) and 0xFF) / 255f
            data[plane + i] = ((pixel shr 8) and 0xFF) / 255f
            data[2 * plane + i] = (pixel and 0xFF) / 255f
        }
        return data
    }
}
