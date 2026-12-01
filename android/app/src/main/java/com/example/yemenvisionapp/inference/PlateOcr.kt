package com.example.yemenvisionapp.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.exp

data class OcrResult(val text: String, val confidence: Float)

/**
 * ONNX Runtime wrapper for the CRNN-CTC plate reader.
 *
 * Expected output: [1, timeSteps, charsetSize] raw logits, read through a flat
 * float buffer (see [YoloDetector] for why).
 */
class PlateOcr(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val spec: OcrSpec,
) {
    private val inputName = session.inputNames.first()

    fun read(bitmap: Bitmap): OcrResult {
        val data = Preprocessing.ocrInput(bitmap, spec.width, spec.height)
        val shape = longArrayOf(1L, 3L, spec.height.toLong(), spec.width.toLong())
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)

        val timeSteps: Int
        val classes: Int
        val logits: FloatArray
        tensor.use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                val output = result[0] as OnnxTensor
                val outShape = output.info.shape
                if (outShape.size != 3) {
                    error("ناتج OCR غير متوقع: أبعاد ${outShape.joinToString("×")}")
                }
                timeSteps = outShape[1].toInt()
                classes = outShape[2].toInt()
                if (classes < spec.charset.size || timeSteps <= 0) {
                    error("عدد أصناف ناتج OCR $classes أقل من المتوقع ${spec.charset.size}")
                }
                val buffer = output.floatBuffer
                logits = FloatArray(timeSteps * classes)
                buffer.get(logits)
            }
        }

        val text = StringBuilder()
        var confidenceSum = 0f
        var confidenceCount = 0
        var previous = -1

        for (t in 0 until timeSteps) {
            val offset = t * classes
            var bestIndex = 0
            var bestValue = logits[offset]
            for (c in 1 until classes) {
                val value = logits[offset + c]
                if (value > bestValue) {
                    bestValue = value
                    bestIndex = c
                }
            }

            var sum = 0f
            for (c in 0 until classes) {
                sum += exp((logits[offset + c] - bestValue).toDouble()).toFloat()
            }
            val probability = if (sum > 0f) 1f / sum else 0f

            // CTC greedy collapse: drop blanks and repeated labels.
            if (bestIndex != spec.blankIndex && bestIndex != previous) {
                text.append(spec.charset.getOrElse(bestIndex) { "" })
                confidenceSum += probability
                confidenceCount++
            }
            previous = bestIndex
        }

        val decoded = text.toString().trim()
        val confidence = if (confidenceCount > 0) confidenceSum / confidenceCount else 0f
        return OcrResult(decoded, confidence)
    }
}
