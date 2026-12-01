package com.example.yemenvisionapp

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.yemenvisionapp.data.AppSettings
import com.example.yemenvisionapp.data.SettingsStore
import com.example.yemenvisionapp.inference.AnalysisMode
import com.example.yemenvisionapp.inference.AnalysisOptions
import com.example.yemenvisionapp.inference.AnalysisResult
import com.example.yemenvisionapp.inference.BenchmarkResult
import com.example.yemenvisionapp.inference.ImageLoader
import com.example.yemenvisionapp.inference.ModelManifest
import com.example.yemenvisionapp.inference.ModelManifestLoader
import com.example.yemenvisionapp.inference.VisionPipeline
import com.example.yemenvisionapp.report.AnalysisReport
import com.example.yemenvisionapp.report.ReportStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

data class UiState(
    val isLoadingModels: Boolean = true,
    val isAnalyzing: Boolean = false,
    val isBenchmarking: Boolean = false,
    val preview: Bitmap? = null,
    val result: AnalysisResult? = null,
    val liveResult: AnalysisResult? = null,
    val liveLatencyMillis: Long = 0L,
    val error: String? = null,
    val settings: AppSettings = AppSettings(),
    val manifest: ModelManifest? = null,
    val modelsReady: Boolean = false,
    val activeProvider: String? = null,
    val liveActive: Boolean = false,
    val reports: List<AnalysisReport> = emptyList(),
    val lastSavedReportId: String? = null,
    val benchmark: BenchmarkResult? = null,
    val navigateToAnalyze: Boolean = false,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val appContext = application.applicationContext
    private val _state = MutableStateFlow(UiState(settings = SettingsStore.load(appContext)))
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var pipeline: VisionPipeline? = null
    private var manifest: ModelManifest? = null
    private var loadJob: Job? = null
    private var analysisJob: Job? = null
    private var releaseJob: Job? = null
    private var pendingBitmap: Bitmap? = null
    private var pendingSource: String = "photo"
    private var isForeground = false

    /** Serialises native inference and guarantees close() waits for it. */
    private val inferenceMutex = Mutex()
    private val liveInFlight = AtomicBoolean(false)

    init {
        viewModelScope.launch(Dispatchers.IO) {
            val reports = ReportStore.load(appContext)
            if (reports.isNotEmpty()) {
                _state.update { it.copy(reports = reports) }
            }
        }
    }

    fun onForeground() {
        if (isForeground) return
        isForeground = true
        ensureModelsLoaded()
    }

    fun onBackground() {
        if (!isForeground) return
        isForeground = false
        analysisJob?.cancel()
        analysisJob = null
        _state.update {
            it.copy(
                isAnalyzing = false,
                isLoadingModels = false,
                modelsReady = false,
                activeProvider = null,
                liveActive = false,
                liveResult = null,
            )
        }
        val toClose = pipeline
        pipeline = null
        if (toClose != null) {
            releaseJob = viewModelScope.launch(Dispatchers.IO) {
                inferenceMutex.withLock { runCatching { toClose.close() } }
            }
        }
    }

    fun retry() {
        if (_state.value.isLoadingModels || _state.value.isAnalyzing) return
        ensureModelsLoaded(reanalyze = _state.value.preview)
    }

    // ---------------------------------------------------------------- settings

    fun setAccurateDetector(enabled: Boolean) {
        if (_state.value.settings.useAccurateDetector == enabled) return
        updateSettings(_state.value.settings.copy(useAccurateDetector = enabled), reload = true)
    }

    fun setHardwareAcceleration(enabled: Boolean) {
        if (_state.value.settings.useHardwareAcceleration == enabled) return
        updateSettings(_state.value.settings.copy(useHardwareAcceleration = enabled), reload = true)
    }

    fun setVehicleConfidence(value: Float) {
        updateSettings(_state.value.settings.copy(vehicleConfidence = value), reload = false)
    }

    fun setPlateConfidence(value: Float) {
        updateSettings(_state.value.settings.copy(plateConfidence = value), reload = false)
    }

    fun setOcrConfidence(value: Float) {
        updateSettings(_state.value.settings.copy(ocrConfidence = value), reload = false)
    }

    fun setLiveDeepScan(enabled: Boolean) {
        updateSettings(_state.value.settings.copy(liveDeepScan = enabled), reload = false)
    }

    fun setAutoSaveReports(enabled: Boolean) {
        updateSettings(_state.value.settings.copy(autoSaveReports = enabled), reload = false)
    }

    private fun updateSettings(settings: AppSettings, reload: Boolean) {
        if (reload && _state.value.isLoadingModels) return
        _state.update { it.copy(settings = settings) }
        SettingsStore.save(appContext, settings)
        if (reload) reloadPipeline()
    }

    private fun reloadPipeline() {
        val bitmap = _state.value.preview
        val old = pipeline
        pipeline = null
        _state.update {
            it.copy(
                result = null,
                liveResult = null,
                error = null,
                modelsReady = false,
                activeProvider = null,
                benchmark = null,
            )
        }
        if (old != null) {
            releaseJob = viewModelScope.launch(Dispatchers.IO) {
                inferenceMutex.withLock { runCatching { old.close() } }
            }
        }
        ensureModelsLoaded(reanalyze = bitmap)
    }

    // --------------------------------------------------------------- analysis

    fun analyze(uri: Uri, source: String = "photo") {
        analysisJob?.cancel()
        analysisJob = viewModelScope.launch {
            _state.update {
                it.copy(
                    isAnalyzing = true,
                    error = null,
                    navigateToAnalyze = true,
                    lastSavedReportId = null,
                    benchmark = null,
                )
            }
            try {
                val bitmap = withContext(Dispatchers.IO) { ImageLoader.load(appContext, uri) }
                _state.update { it.copy(preview = bitmap, result = null) }
                runPhotoAnalysis(bitmap, source)
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                _state.update {
                    it.copy(
                        isAnalyzing = false,
                        error = "تعذر قراءة الصورة: ${t.message ?: t.javaClass.simpleName}",
                    )
                }
            }
        }
    }

    fun captureLiveFrame(uri: Uri) = analyze(uri, source = "camera")

    fun consumeNavigation() {
        _state.update { it.copy(navigateToAnalyze = false) }
    }

    fun setLiveActive(active: Boolean) {
        if (_state.value.liveActive == active) return
        _state.update {
            it.copy(
                liveActive = active,
                liveResult = if (active) it.liveResult else null,
            )
        }
        if (active) ensureModelsLoaded()
    }

    /**
     * Accepts ownership of [bitmap]. Returns true when the frame was queued;
     * in that case the ViewModel recycles the bitmap. When false the caller
     * must recycle it (the frame is dropped to keep the preview responsive).
     */
    fun analyzeLiveFrame(bitmap: Bitmap): Boolean {
        val settings = _state.value.settings
        if (!_state.value.liveActive) return false
        val current = pipeline ?: return false
        if (liveInFlight.getAndSet(true)) return false

        val mode = if (settings.useAccurateDetector && settings.liveDeepScan) {
            AnalysisMode.LIVE_ACCURATE
        } else {
            AnalysisMode.LIVE_FAST
        }
        val options = buildOptions(mode)

        viewModelScope.launch(Dispatchers.Default) {
            try {
                val result = inferenceMutex.withLock {
                    current.analyze(bitmap, options)
                }
                if (_state.value.liveActive) {
                    _state.update {
                        it.copy(
                            liveResult = result,
                            liveLatencyMillis = result.inferenceMillis,
                        )
                    }
                }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                // A single bad frame must not stop the live preview.
            } finally {
                bitmap.recycle()
                liveInFlight.set(false)
            }
        }
        return true
    }

    // ---------------------------------------------------------------- reports

    fun saveCurrentReport() {
        val bitmap = _state.value.preview ?: return
        val result = _state.value.result ?: return
        val provider = _state.value.activeProvider ?: "CPU"
        val label = detectorLabel()
        viewModelScope.launch {
            val report = ReportStore.newReport(
                result = result,
                source = "photo",
                provider = provider,
                detectorLabel = label,
                labels = { name -> _state.value.manifest?.labelFor(name) ?: name },
            )
            val reports = withContext(Dispatchers.IO) {
                ReportStore.add(appContext, report, bitmap)
            }
            _state.update { it.copy(reports = reports, lastSavedReportId = report.id) }
        }
    }

    fun deleteReport(report: AnalysisReport) {
        viewModelScope.launch {
            val reports = withContext(Dispatchers.IO) {
                ReportStore.delete(appContext, report)
            }
            _state.update { it.copy(reports = reports) }
        }
    }

    fun clearReports() {
        viewModelScope.launch {
            withContext(Dispatchers.IO) { ReportStore.clear(appContext) }
            _state.update { it.copy(reports = emptyList(), lastSavedReportId = null) }
        }
    }

    // -------------------------------------------------------------- benchmark

    fun runBenchmark() {
        val current = pipeline ?: return
        if (_state.value.isBenchmarking) return
        val preview = _state.value.preview
        val bitmap = preview ?: createBenchmarkBitmap()
        val ownsBitmap = preview == null
        viewModelScope.launch {
            _state.update { it.copy(isBenchmarking = true, benchmark = null, error = null) }
            try {
                val result = withContext(Dispatchers.Default) {
                    inferenceMutex.withLock {
                        current.benchmark(bitmap, buildOptions(AnalysisMode.PHOTO), runs = 2)
                    }
                }
                _state.update { it.copy(isBenchmarking = false, benchmark = result) }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                _state.update {
                    it.copy(
                        isBenchmarking = false,
                        error = "تعذر تشغيل القياس: ${t.message ?: t.javaClass.simpleName}",
                    )
                }
            } finally {
                if (ownsBitmap) bitmap.recycle()
            }
        }
    }

    // ---------------------------------------------------------------- models

    private fun ensureModelsLoaded(reanalyze: Bitmap? = null) {
        if (!isForeground) return

        if (pipeline != null) {
            if (reanalyze != null) analyzeBitmap(reanalyze, pendingSource)
            return
        }
        if (loadJob?.isActive == true) {
            if (reanalyze != null) {
                pendingBitmap = reanalyze
                pendingSource = "photo"
            }
            return
        }

        loadJob = viewModelScope.launch {
            _state.update { it.copy(isLoadingModels = true, error = null) }
            try {
                releaseJob?.join()
                val loadedManifest = withContext(Dispatchers.IO) {
                    manifest ?: ModelManifestLoader.load(appContext).also { manifest = it }
                }
                val settings = _state.value.settings
                val newPipeline = withContext(Dispatchers.IO) {
                    VisionPipeline.create(
                        appContext,
                        loadedManifest,
                        settings.useAccurateDetector,
                        settings.useHardwareAcceleration,
                    )
                }
                if (!isForeground) {
                    withContext(Dispatchers.IO) { newPipeline.close() }
                    _state.update { it.copy(isLoadingModels = false) }
                    return@launch
                }
                pipeline = newPipeline
                _state.update {
                    it.copy(
                        isLoadingModels = false,
                        modelsReady = true,
                        manifest = loadedManifest,
                        activeProvider = newPipeline.providerLabel,
                    )
                }
                val pending = pendingBitmap
                val source = pendingSource
                pendingBitmap = null
                val target = pending ?: reanalyze
                if (target != null) analyzeBitmap(target, source)
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                _state.update {
                    it.copy(
                        isLoadingModels = false,
                        isAnalyzing = false,
                        modelsReady = false,
                        error = "تعذر تحميل النماذج: ${t.message ?: t.javaClass.simpleName}",
                    )
                }
            }
        }
    }

    private suspend fun runPhotoAnalysis(bitmap: Bitmap, source: String) {
        val current = pipeline
        if (current == null) {
            pendingBitmap = bitmap
            pendingSource = source
            ensureModelsLoaded()
            return
        }
        try {
            val result = inferenceMutex.withLock {
                current.analyze(bitmap, buildOptions(AnalysisMode.PHOTO))
            }
            var reports = _state.value.reports
            var savedId: String? = null
            if (_state.value.settings.autoSaveReports) {
                val report = ReportStore.newReport(
                    result = result,
                    source = source,
                    provider = current.providerLabel,
                    detectorLabel = detectorLabel(),
                    labels = { name -> manifest?.labelFor(name) ?: name },
                )
                reports = withContext(Dispatchers.IO) {
                    ReportStore.add(appContext, report, bitmap)
                }
                savedId = report.id
            }
            _state.update {
                it.copy(
                    isAnalyzing = false,
                    result = result,
                    reports = reports,
                    lastSavedReportId = savedId,
                )
            }
        } catch (t: Throwable) {
            if (t is CancellationException) throw t
            _state.update {
                it.copy(
                    isAnalyzing = false,
                    error = "تعذر تحليل الصورة: ${t.message ?: t.javaClass.simpleName}",
                )
            }
        }
    }

    private fun analyzeBitmap(bitmap: Bitmap, source: String) {
        analysisJob?.cancel()
        analysisJob = viewModelScope.launch {
            _state.update { it.copy(isAnalyzing = true, error = null) }
            runPhotoAnalysis(bitmap, source)
        }
    }

    // ----------------------------------------------------------------- helpers

    private fun buildOptions(mode: AnalysisMode): AnalysisOptions {
        val settings = _state.value.settings
        return AnalysisOptions(
            mode = mode,
            vehicleConfidence = settings.vehicleConfidence,
            plateConfidence = settings.plateConfidence,
            ocrConfidence = settings.ocrConfidence,
        )
    }

    private fun detectorLabel(): String = if (_state.value.settings.useAccurateDetector) {
        "YOLO11m — 21 فئة"
    } else {
        "YOLO11n — 9 فئات"
    }

    private fun createBenchmarkBitmap(): Bitmap {
        val width = 1280
        val height = 720
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        paint.shader = LinearGradient(
            0f, 0f, width.toFloat(), height.toFloat(),
            Color.rgb(24, 36, 58), Color.rgb(70, 92, 120),
            Shader.TileMode.CLAMP,
        )
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), paint)
        paint.shader = null
        paint.color = Color.rgb(180, 190, 205)
        canvas.drawRoundRect(RectF(180f, 330f, 620f, 560f), 26f, 26f, paint)
        paint.color = Color.rgb(40, 48, 60)
        canvas.drawRect(RectF(260f, 420f, 540f, 500f), paint)
        paint.color = Color.rgb(150, 160, 175)
        canvas.drawRoundRect(RectF(700f, 300f, 1140f, 580f), 30f, 30f, paint)
        return bitmap
    }

    override fun onCleared() {
        analysisJob?.cancel()
        loadJob?.cancel()
        releaseJob?.cancel()
        runCatching { pipeline?.close() }
        pipeline = null
        super.onCleared()
    }
}
