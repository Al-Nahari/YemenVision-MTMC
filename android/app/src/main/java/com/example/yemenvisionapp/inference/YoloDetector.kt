package com.example.yemenvisionapp.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.RectF
import java.nio.FloatBuffer

/**
 * ONNX Runtime wrapper for a YOLO11 detector exported by Ultralytics.
 *
 * Expected output: [1, 4 + numClasses, numAnchors], already sigmoid-activated.
 *
 * The output is read through [OnnxTensor.getFloatBuffer] because the Java API
 * returns primitive nested arrays (float[][][]) rather than boxed arrays, and a
 * flat buffer also avoids allocating thousands of tiny objects per frame.
 */
class YoloDetector(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val spec: ModelSpec,
) {
    private val inputName = session.inputNames.first()

    fun detect(bitmap: Bitmap, confidenceThreshold: Float = spec.confThreshold): List<Detection> {
        val letterbox = Preprocessing.letterbox(bitmap, spec.inputSize)
        val shape = longArrayOf(1L, 3L, spec.inputSize.toLong(), spec.inputSize.toLong())
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(letterbox.data), shape)

        val channels: Int
        val anchors: Int
        val scores: FloatArray
        tensor.use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                val output = result[0] as OnnxTensor
                val outShape = output.info.shape
                if (outShape.size != 3) {
                    error("ناتج كاشف غير متوقع: أبعاد ${outShape.joinToString("×")}")
                }
                channels = outShape[1].toInt()
                anchors = outShape[2].toInt()
                if (channels < 4 + spec.classes.size || anchors <= 0) {
                    error("عدد قنوات ناتج الكاشف $channels أقل من المتوقع ${4 + spec.classes.size}")
                }
                val buffer = output.floatBuffer
                scores = FloatArray(channels * anchors)
                buffer.get(scores)
            }
        }

        val candidates = ArrayList<Detection>()
        for (i in 0 until anchors) {
            var bestClass = -1
            var bestScore = 0f
            for (c in spec.classes.indices) {
                val score = scores[(4 + c) * anchors + i]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestClass < 0 || bestScore < confidenceThreshold) continue

            val cx = scores[i]
            val cy = scores[anchors + i]
            val w = scores[2 * anchors + i]
            val h = scores[3 * anchors + i]
            if (!cx.isFinite() || !cy.isFinite() || !w.isFinite() || !h.isFinite() || w <= 0f || h <= 0f) {
                continue
            }

            val left = (cx - w / 2f - letterbox.padX) / letterbox.scale
            val top = (cy - h / 2f - letterbox.padY) / letterbox.scale
            val right = (cx + w / 2f - letterbox.padX) / letterbox.scale
            val bottom = (cy + h / 2f - letterbox.padY) / letterbox.scale

            val box = RectF(
                left.coerceIn(0f, bitmap.width.toFloat()),
                top.coerceIn(0f, bitmap.height.toFloat()),
                right.coerceIn(0f, bitmap.width.toFloat()),
                bottom.coerceIn(0f, bitmap.height.toFloat()),
            )
            if (box.width() < 1f || box.height() < 1f) continue

            candidates.add(Detection(box, bestClass, spec.classes[bestClass], bestScore))
        }

        return DetectionUtils.nms(candidates, spec.iouThreshold, classAware = true)
            .take(spec.maxDetections)
    }
}
