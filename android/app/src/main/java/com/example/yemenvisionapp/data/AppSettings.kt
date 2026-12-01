package com.example.yemenvisionapp.data

import android.content.Context

/** User-tunable settings that shape inference quality and speed. */
data class AppSettings(
    val useAccurateDetector: Boolean = true,
    val useHardwareAcceleration: Boolean = true,
    val vehicleConfidence: Float = 0.25f,
    val plateConfidence: Float = 0.25f,
    val ocrConfidence: Float = 0.30f,
    val liveDeepScan: Boolean = true,
    val autoSaveReports: Boolean = true,
)

object SettingsStore {
    private const val PREFS = "vision_settings_v1"

    fun load(context: Context): AppSettings {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val defaults = AppSettings()
        return AppSettings(
            useAccurateDetector = prefs.getBoolean("accurate", defaults.useAccurateDetector),
            useHardwareAcceleration = prefs.getBoolean("acceleration", defaults.useHardwareAcceleration),
            vehicleConfidence = prefs.getFloat("vehicle_conf", defaults.vehicleConfidence),
            plateConfidence = prefs.getFloat("plate_conf", defaults.plateConfidence),
            ocrConfidence = prefs.getFloat("ocr_conf", defaults.ocrConfidence),
            liveDeepScan = prefs.getBoolean("live_deep", defaults.liveDeepScan),
            autoSaveReports = prefs.getBoolean("auto_reports", defaults.autoSaveReports),
        )
    }

    fun save(context: Context, settings: AppSettings) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putBoolean("accurate", settings.useAccurateDetector)
            .putBoolean("acceleration", settings.useHardwareAcceleration)
            .putFloat("vehicle_conf", settings.vehicleConfidence)
            .putFloat("plate_conf", settings.plateConfidence)
            .putFloat("ocr_conf", settings.ocrConfidence)
            .putBoolean("live_deep", settings.liveDeepScan)
            .putBoolean("auto_reports", settings.autoSaveReports)
            .apply()
    }
}
