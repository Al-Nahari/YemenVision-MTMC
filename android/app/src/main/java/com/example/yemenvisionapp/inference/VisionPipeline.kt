package com.example.yemenvisionapp.inference

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import java.io.Closeable
import java.io.File

/**
 * Runs the full on-device pipeline:
 *   vehicle detector -> plate detector (full image + vehicle crops) -> CRNN OCR.
 *
 * All models are loaded from internal storage with ONNX Runtime. No network
 * access is performed at any point.
 */
class VisionPipeline private constructor(
    private val vehicleSession: OrtSession,
    private val plateSession: OrtSession,
    private val ocrSession: OrtSession,
    private val manifest: ModelManifest,
    vehicleSpec: ModelSpec,
    /** Human-readable list of the execution providers in use. */
    val providerLabel: String,
) : Closeable {

    private val vehicleDetector = YoloDetector(OrtEnvironment.getEnvironment(), vehicleSession, vehicleSpec)
    private val plateDetector = YoloDetector(OrtEnvironment.getEnvironment(), plateSession, manifest.plateDetector)
    private val plateOcr = PlateOcr(OrtEnvironment.getEnvironment(), ocrSession, manifest.plateOcr)

    /** Full-quality analysis used for gallery photos. */
    @Synchronized
    fun analyze(bitmap: Bitmap): AnalysisResult = analyze(bitmap, AnalysisOptions())

    /**
     * PHOTO re-runs the plate detector on the largest vehicle crops. Live
     * modes skip that expensive step in LIVE_FAST and keep it in LIVE_ACCURATE
     * for maximum plate recall. Live modes only OCR the few largest plates.
     */
    @Synchronized
    fun analyze(bitmap: Bitmap, options: AnalysisOptions): AnalysisResult {
        val started = SystemClock.elapsedRealtime()
        val mode = options.mode
        val deepScan = mode != AnalysisMode.LIVE_FAST
        val maxVehicleCrops = if (mode == AnalysisMode.LIVE_ACCURATE) 2 else 3

        val vehicles = vehicleDetector.detect(bitmap, options.vehicleConfidence)

        val plateCandidates = ArrayList<Detection>()
        plateCandidates.addAll(plateDetector.detect(bitmap, options.plateConfidence))

        // Plates are often tiny in a full street photo. Re-running the plate
        // detector on the largest vehicle crops gives the OCR a much better
        // chance, at the cost of a few extra lightweight inferences.
        if (deepScan) {
            val imageArea = bitmap.width.toFloat() * bitmap.height.toFloat()
            val largestVehicles = vehicles
                .sortedByDescending { it.box.width() * it.box.height() }
                .take(maxVehicleCrops)
            for (vehicle in largestVehicles) {
                val cropRect = expandedRect(vehicle.box, 0.15f, bitmap)
                val cropArea = cropRect.width().toFloat() * cropRect.height().toFloat()
                if (cropArea > imageArea * 0.90f) continue

                val crop = Bitmap.createBitmap(
                    bitmap,
                    cropRect.left,
                    cropRect.top,
                    cropRect.width(),
                    cropRect.height(),
                )
                try {
                    for (detection in plateDetector.detect(crop, options.plateConfidence)) {
                        plateCandidates.add(
                            detection.copy(
                                box = RectF(
                                    detection.box.left + cropRect.left,
                                    detection.box.top + cropRect.top,
                                    detection.box.right + cropRect.left,
                                    detection.box.bottom + cropRect.top,
                                ),
                            ),
                        )
                    }
                } finally {
                    if (crop !== bitmap) crop.recycle()
                }
            }
        }

        var plates = DetectionUtils.nms(plateCandidates, 0.5f, classAware = false)
            .take(manifest.plateDetector.maxDetections)
        if (mode != AnalysisMode.PHOTO) {
            // OCR is the most expensive stage. Live mode only reads the
            // largest plates, which are also the most likely to be legible.
            plates = plates
                .sortedByDescending { it.box.width() * it.box.height() }
                .take(LIVE_MAX_PLATES)
        }

        val readings = ArrayList<PlateReading>(plates.size)
        for (plate in plates) {
            if (plate.box.width() < 12f || plate.box.height() < 6f) continue
            val cropRect = expandedRect(plate.box, 0.10f, bitmap)
            val crop = Bitmap.createBitmap(
                bitmap,
                cropRect.left,
                cropRect.top,
                cropRect.width(),
                cropRect.height(),
            )
            try {
                val ocrResult = plateOcr.read(crop)
                if (ocrResult.text.isNotBlank() && ocrResult.confidence >= options.ocrConfidence) {
                    readings.add(
                        PlateReading(
                            box = plate.box,
                            detectionConfidence = plate.confidence,
                            text = ocrResult.text,
                            textConfidence = ocrResult.confidence,
                            vehicleIndex = associate(plate.box, vehicles),
                        ),
                    )
                }
            } finally {
                if (crop !== bitmap) crop.recycle()
            }
        }

        return AnalysisResult(
            vehicles = vehicles,
            plates = readings,
            inferenceMillis = SystemClock.elapsedRealtime() - started,
            imageWidth = bitmap.width,
            imageHeight = bitmap.height,
        )
    }

    /**
     * Measures the three pipeline stages on [bitmap] with the current
     * sessions. A warm-up call is made first so timings reflect steady state.
     */
    @Synchronized
    fun benchmark(bitmap: Bitmap, options: AnalysisOptions, runs: Int = 2): BenchmarkResult {
        val safeRuns = runs.coerceIn(1, 5)
        val warmVehicles = vehicleDetector.detect(bitmap, options.vehicleConfidence)
        val plateDetections = plateDetector.detect(bitmap, options.plateConfidence)

        val ocrCrop: Bitmap = if (plateDetections.isNotEmpty()) {
            val rect = expandedRect(plateDetections.first().box, 0.10f, bitmap)
            Bitmap.createBitmap(bitmap, rect.left, rect.top, rect.width(), rect.height())
        } else {
            val width = (bitmap.width * 0.4f).toInt().coerceAtLeast(32)
            val height = (bitmap.height * 0.2f).toInt().coerceAtLeast(16)
            Bitmap.createBitmap(
                bitmap,
                (bitmap.width - width) / 2,
                (bitmap.height - height) / 2,
                width,
                height,
            )
        }

        try {
            plateOcr.read(ocrCrop)
            val vehicleMs = averageMillis(safeRuns) {
                vehicleDetector.detect(bitmap, options.vehicleConfidence)
            }
            val plateMs = averageMillis(safeRuns) {
                plateDetector.detect(bitmap, options.plateConfidence)
            }
            val ocrMs = averageMillis(safeRuns) { plateOcr.read(ocrCrop) }
            return BenchmarkResult(
                providerLabel = providerLabel,
                runs = safeRuns,
                stages = listOf(
                    BenchmarkStage("كاشف المركبات", vehicleMs),
                    BenchmarkStage("كاشف اللوحات", plateMs),
                    BenchmarkStage("قارئ اللوحات", ocrMs),
                ),
                vehicles = warmVehicles.size,
                plates = plateDetections.size,
            )
        } finally {
            if (ocrCrop !== bitmap) ocrCrop.recycle()
        }
    }

    private inline fun averageMillis(runs: Int, block: () -> Unit): Double {
        val start = SystemClock.elapsedRealtimeNanos()
        repeat(runs) { block() }
        val elapsed = SystemClock.elapsedRealtimeNanos() - start
        return elapsed / 1_000_000.0 / runs
    }

    @Synchronized
    override fun close() {
        runCatching { vehicleSession.close() }
        runCatching { plateSession.close() }
        runCatching { ocrSession.close() }
    }

    private fun expandedRect(box: RectF, fraction: Float, bitmap: Bitmap): Rect {
        val padX = box.width() * fraction
        val padY = box.height() * fraction
        val left = (box.left - padX).coerceIn(0f, (bitmap.width - 1).coerceAtLeast(0).toFloat()).toInt()
        val top = (box.top - padY).coerceIn(0f, (bitmap.height - 1).coerceAtLeast(0).toFloat()).toInt()
        val right = (box.right + padX).coerceIn(left + 1f, bitmap.width.toFloat()).toInt()
        val bottom = (box.bottom + padY).coerceIn(top + 1f, bitmap.height.toFloat()).toInt()
        return Rect(left, top, right, bottom)
    }

    /** Finds the smallest vehicle box that contains the plate centre. */
    private fun associate(plate: RectF, vehicles: List<Detection>): Int? {
        val centerX = plate.centerX()
        val centerY = plate.centerY()
        var bestIndex: Int? = null
        var bestArea = Float.MAX_VALUE
        vehicles.forEachIndexed { index, vehicle ->
            if (vehicle.box.contains(centerX, centerY)) {
                val area = vehicle.box.width() * vehicle.box.height()
                if (area < bestArea) {
                    bestArea = area
                    bestIndex = index
                }
            }
        }
        if (bestIndex != null) return bestIndex

        var bestIou = 0f
        vehicles.forEachIndexed { index, vehicle ->
            val overlap = DetectionUtils.iou(vehicle.box, plate)
            if (overlap > bestIou) {
                bestIou = overlap
                bestIndex = index
            }
        }
        return if (bestIou >= 0.10f) bestIndex else null
    }

    companion object {
        private const val TAG = "VisionPipeline"
        private const val LIVE_MAX_PLATES = 4
        private val copyLock = Any()

        fun create(
            context: Context,
            manifest: ModelManifest,
            useAccurateDetector: Boolean,
            hardwareAcceleration: Boolean,
        ): VisionPipeline {
            val modelDir = prepareModelDir(context, manifest)
            val vehicleSpec = if (useAccurateDetector) {
                manifest.vehicleDetector
            } else {
                manifest.vehicleDetectorLight
            }
            return try {
                createInternal(modelDir, manifest, vehicleSpec, hardwareAcceleration)
            } catch (t: Throwable) {
                if (!hardwareAcceleration) throw t
                // Some devices/drivers reject NNAPI or XNNPACK partitioning;
                // never leave the user without a working pipeline.
                Log.w(TAG, "Accelerated sessions failed; retrying on CPU", t)
                createInternal(modelDir, manifest, vehicleSpec, hardwareAcceleration = false)
            }
        }

        private fun createInternal(
            modelDir: File,
            manifest: ModelManifest,
            vehicleSpec: ModelSpec,
            hardwareAcceleration: Boolean,
        ): VisionPipeline {
            val env = OrtEnvironment.getEnvironment()
            val options = OrtSession.SessionOptions()
            var vehicleSession: OrtSession? = null
            var plateSession: OrtSession? = null
            var ocrSession: OrtSession? = null
            try {
                val cores = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
                options.setIntraOpNumThreads(cores)
                options.setInterOpNumThreads(1)
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)

                val providers = ArrayList<String>()
                if (hardwareAcceleration) {
                    runCatching { options.addNnapi() }
                        .onSuccess { providers.add("NNAPI (GPU/NPU)") }
                        .onFailure { Log.w(TAG, "NNAPI unavailable", it) }
                }
                runCatching {
                    options.addXnnpack(mapOf("intra_op_num_threads" to cores.toString()))
                }
                    .onSuccess { providers.add("XNNPACK") }
                    .onFailure { Log.w(TAG, "XNNPACK unavailable", it) }
                providers.add("CPU")
                val providerLabel = providers.joinToString(" + ")

                vehicleSession = env.createSession(File(modelDir, vehicleSpec.file).absolutePath, options)
                plateSession = env.createSession(File(modelDir, manifest.plateDetector.file).absolutePath, options)
                ocrSession = env.createSession(File(modelDir, manifest.plateOcr.file).absolutePath, options)

                return VisionPipeline(
                    vehicleSession = vehicleSession,
                    plateSession = plateSession,
                    ocrSession = ocrSession,
                    manifest = manifest,
                    vehicleSpec = vehicleSpec,
                    providerLabel = providerLabel,
                )
            } catch (t: Throwable) {
                runCatching { vehicleSession?.close() }
                runCatching { plateSession?.close() }
                runCatching { ocrSession?.close() }
                throw t
            } finally {
                runCatching { options.close() }
            }
        }

        /**
         * ONNX Runtime is happiest with real files. Copy the bundled models
         * once per manifest version into internal storage so the runtime can
         * mmap them instead of keeping a 120+ MB byte array in memory.
         */
        private fun prepareModelDir(context: Context, manifest: ModelManifest): File = synchronized(copyLock) {
            val dir = File(context.filesDir, "models")
            val marker = File(dir, ".version")
            val version = manifest.generatedAt
            val upToDate = marker.exists() && marker.readText() == version
            if (!upToDate) {
                dir.deleteRecursively()
                dir.mkdirs()
                val files = listOf(
                    manifest.vehicleDetector.file,
                    manifest.vehicleDetectorLight.file,
                    manifest.plateDetector.file,
                    manifest.plateOcr.file,
                ).distinct()
                for (name in files) {
                    val target = File(dir, name)
                    context.assets.open("models/$name").use { input ->
                        target.outputStream().use { output -> input.copyTo(output) }
                    }
                }
                marker.writeText(version)
            }
            dir
        }
    }
}
