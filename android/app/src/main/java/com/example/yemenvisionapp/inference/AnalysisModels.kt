package com.example.yemenvisionapp.inference

import android.graphics.RectF

/** Configuration for one YOLO-style detector. */
data class ModelSpec(
    val file: String,
    val inputSize: Int,
    val classes: List<String>,
    val confThreshold: Float,
    val iouThreshold: Float,
    val maxDetections: Int,
)

/** Configuration for the CRNN-CTC plate reader. */
data class OcrSpec(
    val file: String,
    val height: Int,
    val width: Int,
    val charset: List<String>,
    val blankIndex: Int,
)

/** Everything the app needs to know about the bundled ONNX models. */
data class ModelManifest(
    val generatedAt: String,
    val vehicleDetector: ModelSpec,
    val vehicleDetectorLight: ModelSpec,
    val plateDetector: ModelSpec,
    val plateOcr: OcrSpec,
    val arabicLabels: Map<String, String>,
) {
    fun labelFor(className: String): String = arabicLabels[className] ?: className
}

/** A detected object in original image coordinates. */
data class Detection(
    val box: RectF,
    val classId: Int,
    val className: String,
    val confidence: Float,
)

/** A plate detection plus the decoded OCR text. */
data class PlateReading(
    val box: RectF,
    val detectionConfidence: Float,
    val text: String,
    val textConfidence: Float,
    val vehicleIndex: Int?,
)

/** Result of running the full on-device pipeline on one image. */
data class AnalysisResult(
    val vehicles: List<Detection>,
    val plates: List<PlateReading>,
    val inferenceMillis: Long,
    val imageWidth: Int,
    val imageHeight: Int,
)

/** Controls how much work the pipeline does for a given input. */
enum class AnalysisMode {
    /** Gallery photos: best possible recall, full vehicle-crop scan. */
    PHOTO,

    /** Live frames with the light detector: lowest latency. */
    LIVE_FAST,

    /** Live frames with the accurate detector: vehicle-crop scan enabled. */
    LIVE_ACCURATE,
}

/** Per-call thresholds and quality knobs (no session reload required). */
data class AnalysisOptions(
    val mode: AnalysisMode = AnalysisMode.PHOTO,
    val vehicleConfidence: Float = 0.25f,
    val plateConfidence: Float = 0.25f,
    val ocrConfidence: Float = 0f,
)

/** One stage of the on-device benchmark. */
data class BenchmarkStage(val name: String, val averageMillis: Double)

data class BenchmarkResult(
    val providerLabel: String,
    val runs: Int,
    val stages: List<BenchmarkStage>,
    val vehicles: Int,
    val plates: Int,
) {
    val totalMillis: Double get() = stages.sumOf { it.averageMillis }
}
