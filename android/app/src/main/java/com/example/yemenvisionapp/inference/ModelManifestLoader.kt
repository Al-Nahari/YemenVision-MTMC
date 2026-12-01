package com.example.yemenvisionapp.inference

import android.content.Context
import org.json.JSONObject

/** Reads models/models.json from the APK assets. */
object ModelManifestLoader {

    fun load(context: Context): ModelManifest {
        val json = context.assets.open("models/models.json")
            .bufferedReader(Charsets.UTF_8)
            .use { it.readText() }
        val root = JSONObject(json)
        return ModelManifest(
            generatedAt = root.optString("generatedAt", "1"),
            vehicleDetector = parseSpec(root.getJSONObject("vehicleDetector")),
            vehicleDetectorLight = parseSpec(root.getJSONObject("vehicleDetectorLight")),
            plateDetector = parseSpec(root.getJSONObject("plateDetector")),
            plateOcr = parseOcr(root.getJSONObject("plateOcr")),
            arabicLabels = parseLabels(root.optJSONObject("arabicLabels")),
        )
    }

    private fun parseSpec(obj: JSONObject): ModelSpec {
        val classesJson = obj.getJSONArray("classes")
        val classes = List(classesJson.length()) { classesJson.getString(it) }
        return ModelSpec(
            file = obj.getString("file"),
            inputSize = obj.getInt("inputSize"),
            classes = classes,
            confThreshold = obj.optDouble("confThreshold", 0.25).toFloat(),
            iouThreshold = obj.optDouble("iouThreshold", 0.45).toFloat(),
            maxDetections = obj.optInt("maxDetections", 50),
        )
    }

    private fun parseOcr(obj: JSONObject): OcrSpec {
        val charsetJson = obj.getJSONArray("charset")
        return OcrSpec(
            file = obj.getString("file"),
            height = obj.getInt("height"),
            width = obj.getInt("width"),
            charset = List(charsetJson.length()) { charsetJson.getString(it) },
            blankIndex = obj.optInt("blankIndex", 0),
        )
    }

    private fun parseLabels(obj: JSONObject?): Map<String, String> {
        if (obj == null) return emptyMap()
        val labels = LinkedHashMap<String, String>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val key = keys.next()
            labels[key] = obj.getString(key)
        }
        return labels
    }
}
