package com.example.yemenvisionapp.report

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import com.example.yemenvisionapp.inference.AnalysisResult
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import kotlin.math.max

data class ReportVehicle(
    val className: String,
    val label: String,
    val confidence: Float,
    val box: RectF,
)

data class ReportPlate(
    val text: String,
    val textConfidence: Float,
    val detectionConfidence: Float,
    val box: RectF,
    val vehicleIndex: Int?,
)

/** A persisted, shareable snapshot of one full pipeline run. */
data class AnalysisReport(
    val id: String,
    val timestamp: Long,
    val source: String,
    val provider: String,
    val detectorLabel: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val inferenceMillis: Long,
    val vehicles: List<ReportVehicle>,
    val plates: List<ReportPlate>,
    val thumbnail: String?,
) {
    val averageVehicleConfidence: Float
        get() = if (vehicles.isEmpty()) 0f else vehicles.map { it.confidence }.average().toFloat()

    val averageOcrConfidence: Float
        get() = if (plates.isEmpty()) 0f else plates.map { it.textConfidence }.average().toFloat()

    fun toShareText(): String = buildString {
        appendLine("تقرير يمن فيجن — تحليل على الجهاز")
        appendLine("التاريخ: ${java.text.DateFormat.getDateTimeInstance().format(java.util.Date(timestamp))}")
        appendLine("النموذج: $detectorLabel")
        appendLine("المحرك: $provider")
        appendLine("زمن الاستدلال: $inferenceMillis مللي ثانية")
        appendLine("الأبعاد: ${imageWidth} × ${imageHeight}")
        appendLine()
        appendLine("المركبات (${vehicles.size}):")
        vehicles.forEach {
            appendLine("• ${it.label} (${it.className}) — ${(it.confidence * 100).toInt()}%")
        }
        appendLine()
        appendLine("اللوحات (${plates.size}):")
        plates.forEach {
            appendLine("• ${it.text} — قراءة ${(it.textConfidence * 100).toInt()}% / كشف ${(it.detectionConfidence * 100).toInt()}%")
        }
        appendLine()
        append("جميع العمليات نُفذت محلياً على الهاتف دون إنترنت.")
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("timestamp", timestamp)
        put("source", source)
        put("provider", provider)
        put("detectorLabel", detectorLabel)
        put("imageWidth", imageWidth)
        put("imageHeight", imageHeight)
        put("inferenceMillis", inferenceMillis)
        put("thumbnail", thumbnail ?: JSONObject.NULL)
        put("vehicles", JSONArray().apply {
            vehicles.forEach { vehicle ->
                put(JSONObject().apply {
                    put("className", vehicle.className)
                    put("label", vehicle.label)
                    put("confidence", vehicle.confidence.toDouble())
                    put("box", vehicle.box.toJsonArray())
                })
            }
        })
        put("plates", JSONArray().apply {
            plates.forEach { plate ->
                put(JSONObject().apply {
                    put("text", plate.text)
                    put("textConfidence", plate.textConfidence.toDouble())
                    put("detectionConfidence", plate.detectionConfidence.toDouble())
                    put("box", plate.box.toJsonArray())
                    put("vehicleIndex", plate.vehicleIndex ?: -1)
                })
            }
        })
    }

    companion object {
        fun fromJson(json: JSONObject): AnalysisReport = AnalysisReport(
            id = json.getString("id"),
            timestamp = json.getLong("timestamp"),
            source = json.optString("source", "photo"),
            provider = json.optString("provider", "CPU"),
            detectorLabel = json.optString("detectorLabel", "YOLO"),
            imageWidth = json.optInt("imageWidth", 0),
            imageHeight = json.optInt("imageHeight", 0),
            inferenceMillis = json.optLong("inferenceMillis", 0L),
            vehicles = json.optJSONArray("vehicles")?.let { array ->
                List(array.length()) { index ->
                    val item = array.getJSONObject(index)
                    ReportVehicle(
                        className = item.getString("className"),
                        label = item.optString("label", item.getString("className")),
                        confidence = item.getDouble("confidence").toFloat(),
                        box = item.getJSONArray("box").toRectF(),
                    )
                }
            } ?: emptyList(),
            plates = json.optJSONArray("plates")?.let { array ->
                List(array.length()) { index ->
                    val item = array.getJSONObject(index)
                    val vehicleIndex = item.optInt("vehicleIndex", -1)
                    ReportPlate(
                        text = item.getString("text"),
                        textConfidence = item.getDouble("textConfidence").toFloat(),
                        detectionConfidence = item.getDouble("detectionConfidence").toFloat(),
                        box = item.getJSONArray("box").toRectF(),
                        vehicleIndex = if (vehicleIndex >= 0) vehicleIndex else null,
                    )
                }
            } ?: emptyList(),
            thumbnail = json.optString("thumbnail").takeIf { it.isNotBlank() && it != "null" },
        )
    }
}

private fun RectF.toJsonArray() = JSONArray().apply {
    put(left.toDouble())
    put(top.toDouble())
    put(right.toDouble())
    put(bottom.toDouble())
}

private fun JSONArray.toRectF(): RectF = RectF(
    getDouble(0).toFloat(),
    getDouble(1).toFloat(),
    getDouble(2).toFloat(),
    getDouble(3).toFloat(),
)

object ReportStore {
    private const val DIR = "reports"
    private const val THUMBS = "thumbs"
    private const val FILE = "reports.json"
    private const val MAX_REPORTS = 60
    private const val THUMB_MAX_SIDE = 720

    fun load(context: Context): List<AnalysisReport> {
        val file = File(reportDir(context), FILE)
        if (!file.exists()) return emptyList()
        return runCatching {
            val array = JSONArray(file.readText())
            List(array.length()) { index ->
                AnalysisReport.fromJson(array.getJSONObject(index))
            }
        }.getOrDefault(emptyList())
    }

    fun add(
        context: Context,
        report: AnalysisReport,
        bitmap: Bitmap?,
    ): List<AnalysisReport> {
        val thumbnail = bitmap?.let { saveThumbnail(context, it, report.id) }
        val stored = report.copy(thumbnail = thumbnail)
        val reports = (listOf(stored) + load(context).filterNot { it.id == stored.id })
            .take(MAX_REPORTS)
        persist(context, reports)
        return reports
    }

    fun delete(context: Context, report: AnalysisReport): List<AnalysisReport> {
        report.thumbnail?.let { name ->
            runCatching { File(File(reportDir(context), THUMBS), name).delete() }
        }
        val reports = load(context).filterNot { it.id == report.id }
        persist(context, reports)
        return reports
    }

    fun clear(context: Context) {
        reportDir(context).deleteRecursively()
    }

    fun loadThumbnail(context: Context, name: String?): Bitmap? {
        if (name.isNullOrBlank()) return null
        val file = File(File(reportDir(context), THUMBS), name)
        if (!file.exists()) return null
        return runCatching { BitmapFactory.decodeFile(file.absolutePath) }.getOrNull()
    }

    fun newReport(
        result: AnalysisResult,
        source: String,
        provider: String,
        detectorLabel: String,
        labels: (String) -> String,
    ): AnalysisReport = AnalysisReport(
        id = UUID.randomUUID().toString(),
        timestamp = System.currentTimeMillis(),
        source = source,
        provider = provider,
        detectorLabel = detectorLabel,
        imageWidth = result.imageWidth,
        imageHeight = result.imageHeight,
        inferenceMillis = result.inferenceMillis,
        vehicles = result.vehicles.map {
            ReportVehicle(
                className = it.className,
                label = labels(it.className),
                confidence = it.confidence,
                box = it.box,
            )
        },
        plates = result.plates.map {
            ReportPlate(
                text = it.text,
                textConfidence = it.textConfidence,
                detectionConfidence = it.detectionConfidence,
                box = it.box,
                vehicleIndex = it.vehicleIndex,
            )
        },
        thumbnail = null,
    )

    private fun persist(context: Context, reports: List<AnalysisReport>) {
        val dir = reportDir(context)
        dir.mkdirs()
        val array = JSONArray().apply { reports.forEach { put(it.toJson()) } }
        val target = File(dir, FILE)
        val temp = File(dir, "$FILE.tmp")
        temp.writeText(array.toString())
        if (target.exists()) target.delete()
        temp.renameTo(target)
    }

    private fun saveThumbnail(context: Context, bitmap: Bitmap, id: String): String? {
        val dir = File(reportDir(context), THUMBS)
        dir.mkdirs()
        val scale = THUMB_MAX_SIDE.toFloat() / max(bitmap.width, bitmap.height)
        val target = if (scale < 1f) {
            Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * scale).toInt().coerceAtLeast(1),
                (bitmap.height * scale).toInt().coerceAtLeast(1),
                true,
            )
        } else {
            bitmap
        }
        return runCatching {
            val name = "$id.jpg"
            File(dir, name).outputStream().use { output ->
                target.compress(Bitmap.CompressFormat.JPEG, 85, output)
            }
            name
        }.getOrNull().also {
            if (target !== bitmap) target.recycle()
        }
    }

    private fun reportDir(context: Context) = File(context.filesDir, DIR)
}
