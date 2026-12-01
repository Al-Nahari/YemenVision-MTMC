package com.example.yemenvisionapp.inference

import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min

object DetectionUtils {

    fun iou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interWidth = interRight - interLeft
        val interHeight = interBottom - interTop
        if (interWidth <= 0f || interHeight <= 0f) return 0f
        val intersection = interWidth * interHeight
        val union = a.width() * a.height() + b.width() * b.height() - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    /** Standard greedy NMS. Set [classAware] to false to merge duplicates across classes. */
    fun nms(
        detections: List<Detection>,
        iouThreshold: Float,
        classAware: Boolean = true,
    ): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        val sorted = detections.sortedByDescending { it.confidence }
        val suppressed = BooleanArray(sorted.size)
        val kept = ArrayList<Detection>(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val candidate = sorted[i]
            kept.add(candidate)
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                val other = sorted[j]
                if (classAware && candidate.classId != other.classId) continue
                if (iou(candidate.box, other.box) > iouThreshold) suppressed[j] = true
            }
        }
        return kept
    }
}
