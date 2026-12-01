package com.example.yemenvisionapp.ui.screens

import android.content.Context
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.RestartAlt
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.yemenvisionapp.MainViewModel
import com.example.yemenvisionapp.UiState
import com.example.yemenvisionapp.data.AppSettings
import com.example.yemenvisionapp.inference.BenchmarkResult
import com.example.yemenvisionapp.inference.ModelManifest
import com.example.yemenvisionapp.inference.ModelSpec
import com.example.yemenvisionapp.inference.OcrSpec
import com.example.yemenvisionapp.ui.components.InfoChip
import com.example.yemenvisionapp.ui.components.PlateAmber
import com.example.yemenvisionapp.ui.components.SectionTitle
import com.example.yemenvisionapp.ui.components.VehicleGreen
import java.util.Locale
import kotlin.math.roundToInt

@Composable
fun ModelsScreen(state: UiState, viewModel: MainViewModel) {
    val context = LocalContext.current
    val settings = state.settings
    val manifest = state.manifest

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        EngineHero(state)

        SectionTitle(
            title = "كاشف المركبات",
            subtitle = "اختر بين أعلى دقة أو أعلى سرعة",
        )
        ModelChoiceCard(
            title = "YOLO11m — الدقة العالية",
            badge = "21 فئة",
            subtitle = "كشف أدق للمركبات مع فحص إضافي للوحات داخل المركبات",
            spec = manifest?.vehicleDetector,
            fileSize = assetSize(context, manifest?.vehicleDetector?.file),
            selected = settings.useAccurateDetector,
            enabled = !state.isLoadingModels && !state.isAnalyzing,
            onSelect = { viewModel.setAccurateDetector(true) },
        )
        ModelChoiceCard(
            title = "YOLO11n — الوضع السريع",
            badge = "9 فئات",
            subtitle = "أخف على الذاكرة وأسرع في الإطارات المباشرة",
            spec = manifest?.vehicleDetectorLight,
            fileSize = assetSize(context, manifest?.vehicleDetectorLight?.file),
            selected = !settings.useAccurateDetector,
            enabled = !state.isLoadingModels && !state.isAnalyzing,
            onSelect = { viewModel.setAccurateDetector(false) },
        )

        SettingsCard {
            ToggleRow(
                icon = Icons.Rounded.Bolt,
                title = "تسريع العتاد — GPU/NPU",
                subtitle = state.activeProvider?.let { "المحرك النشط: $it" }
                    ?: "NNAPI ثم XNNPACK مع احتياطي CPU تلقائي",
                checked = settings.useHardwareAcceleration,
                enabled = !state.isLoadingModels && !state.isAnalyzing,
                onCheckedChange = viewModel::setHardwareAcceleration,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                InfoChip("NNAPI", color = MaterialTheme.colorScheme.primary)
                InfoChip("XNNPACK", color = MaterialTheme.colorScheme.secondary)
                InfoChip("CPU fallback", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }

        SectionTitle(
            title = "عتبات الثقة",
            subtitle = "تُطبّق فوراً دون إعادة تحميل النماذج",
            trailing = {
                TextButton(onClick = {
                    viewModel.setVehicleConfidence(0.25f)
                    viewModel.setPlateConfidence(0.25f)
                    viewModel.setOcrConfidence(0.30f)
                }) {
                    Icon(Icons.Rounded.RestartAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("استعادة")
                }
            },
        )
        SettingsCard {
            ThresholdSlider(
                label = "ثقة كشف المركبات",
                value = settings.vehicleConfidence,
                accent = MaterialTheme.colorScheme.primary,
                onChange = viewModel::setVehicleConfidence,
            )
            ThresholdSlider(
                label = "ثقة كشف اللوحات",
                value = settings.plateConfidence,
                accent = PlateAmber,
                onChange = viewModel::setPlateConfidence,
            )
            ThresholdSlider(
                label = "ثقة قراءة OCR",
                value = settings.ocrConfidence,
                accent = MaterialTheme.colorScheme.secondary,
                onChange = viewModel::setOcrConfidence,
            )
            Text(
                "خفض العتبات يزيد الاكتشاف لكنه قد يضيف قراءات خاطئة. القيم الموصى بها: مركبات 25%، لوحات 25%، OCR 30%.",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        SectionTitle(title = "سلوك التحليل", subtitle = "تحكم في الدقة والسرعة والتقارير")
        SettingsCard {
            ToggleRow(
                icon = Icons.Rounded.Tune,
                title = "الفحص العميق في الكاميرا",
                subtitle = "فحص اللوحات داخل أكبر المركبات أثناء البث المباشر — أدق لكن أبطأ",
                checked = settings.liveDeepScan,
                onCheckedChange = viewModel::setLiveDeepScan,
            )
            ToggleRow(
                icon = Icons.Rounded.CheckCircle,
                title = "حفظ التقارير تلقائياً",
                subtitle = "كل تحليل ناجح يُضاف إلى مركز التقارير مع الصورة المصغرة",
                checked = settings.autoSaveReports,
                onCheckedChange = viewModel::setAutoSaveReports,
            )
        }

        SectionTitle(
            title = "قياس الأداء",
            subtitle = "زمن كل مرحلة على جهازك الفعلي",
        )
        BenchmarkCard(
            benchmark = state.benchmark,
            running = state.isBenchmarking,
            enabled = state.modelsReady && !state.isBenchmarking,
            onRun = viewModel::runBenchmark,
        )

        SectionTitle(
            title = "تفاصيل النماذج",
            subtitle = "كل النماذج مدمجة في التطبيق وتعمل محلياً",
        )
        SpecCard(
            title = "كاشف اللوحات",
            subtitle = "YOLO — يكتشف لوحات المركبات ثم يمررها لقارئ OCR",
            spec = manifest?.plateDetector,
            extra = "النموذج يعمل على الصورة الكاملة وعلى قصاصات المركبات",
        )
        SpecCard(
            title = "قارئ اللوحات CRNN",
            subtitle = "شبكة تسلسلية مع CTC لفك رموز اللوحة",
            ocr = manifest?.plateOcr,
            extra = manifest?.plateOcr?.let {
                "دقة الإدخال ${it.width}×${it.height} • ${it.charset.size} رمزاً"
            },
        )

        if (manifest != null) {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = MaterialTheme.shapes.large,
                border = androidx.compose.foundation.BorderStroke(
                    1.dp,
                    MaterialTheme.colorScheme.outlineVariant,
                ),
            ) {
                Column(
                    modifier = Modifier.fillMaxWidth().padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        "الفئات المدعومة في النموذج الدقيق",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        manifest.vehicleDetector.classes
                            .joinToString(" • ") { manifest.labelFor(it) },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Text(
            "لا يوجد اتصال بخادم ولا تُحفظ الصور خارج الجهاز. حذف التقارير يمسح صورها نهائياً.",
            modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
    }
}

@Composable
private fun EngineHero(state: UiState) {
    Card(
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(
                    Brush.linearGradient(
                        listOf(
                            MaterialTheme.colorScheme.primary.copy(alpha = 0.10f),
                            MaterialTheme.colorScheme.secondary.copy(alpha = 0.07f),
                        ),
                    ),
                )
                .padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(52.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        Icons.Rounded.Memory,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(27.dp),
                    )
                }
                Spacer(Modifier.width(12.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        "محرك الرؤية",
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.ExtraBold,
                    )
                    Text(
                        if (state.modelsReady) {
                            "جاهز للتحليل — ${state.activeProvider ?: "CPU"}"
                        } else if (state.isLoadingModels) {
                            "جارٍ تحميل النماذج وتهيئة المسرّعات..."
                        } else {
                            "بانتظار تحميل النماذج"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (state.isLoadingModels) {
                    CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.5.dp)
                } else {
                    InfoChip(
                        if (state.modelsReady) "نشط" else "متوقف",
                        color = if (state.modelsReady) VehicleGreen else MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            Text(
                "ثلاثة نماذج ONNX تعمل معاً داخل الهاتف: كاشف مركبات، كاشف لوحات، وقارئ نصوص. لا يُرسل أي إطار إلى الإنترنت.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun ModelChoiceCard(
    title: String,
    badge: String,
    subtitle: String,
    spec: ModelSpec?,
    fileSize: String?,
    selected: Boolean,
    enabled: Boolean,
    onSelect: () -> Unit,
) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .then(
                if (enabled) {
                    Modifier.clip(MaterialTheme.shapes.large).background(Color.Transparent)
                } else {
                    Modifier
                },
            ),
        colors = CardDefaults.cardColors(
            containerColor = if (selected) {
                MaterialTheme.colorScheme.primary.copy(alpha = 0.09f)
            } else {
                MaterialTheme.colorScheme.surface
            },
        ),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(
            if (selected) 1.5.dp else 1.dp,
            if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            RadioButton(
                selected = selected,
                onClick = { if (enabled) onSelect() },
                enabled = enabled,
            )
            Spacer(Modifier.width(8.dp))
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        title,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                    )
                    Spacer(Modifier.width(6.dp))
                    InfoChip(badge, color = MaterialTheme.colorScheme.secondary)
                }
                Text(
                    subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    buildString {
                        spec?.let {
                            append("إدخال ${it.inputSize}px • ${it.classes.size} فئة")
                        }
                        if (fileSize != null) {
                            if (isNotEmpty()) append(" • ")
                            append(fileSize)
                        }
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            if (selected) {
                Icon(
                    Icons.Rounded.CheckCircle,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                )
            }
        }
    }
}

@Composable
private fun SettingsCard(content: @Composable () -> Unit) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            content()
        }
    }
}

@Composable
private fun ToggleRow(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    subtitle: String,
    checked: Boolean,
    enabled: Boolean = true,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            icon,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(22.dp),
        )
        Spacer(Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                title,
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Spacer(Modifier.width(8.dp))
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            enabled = enabled,
            colors = SwitchDefaults.colors(checkedThumbColor = MaterialTheme.colorScheme.onPrimary),
        )
    }
}

@Composable
private fun ThresholdSlider(
    label: String,
    value: Float,
    accent: Color,
    onChange: (Float) -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                label,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.weight(1f),
            )
            Text(
                "${(value * 100).roundToInt()}%",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold,
                color = accent,
            )
        }
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = 0.05f..0.90f,
        )
    }
}

@Composable
private fun BenchmarkCard(
    benchmark: BenchmarkResult?,
    running: Boolean,
    enabled: Boolean,
    onRun: () -> Unit,
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    Icons.Rounded.Speed,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.tertiary,
                )
                Spacer(Modifier.width(9.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        "اختبار سرعة الاستدلال",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        "يقيس كاشف المركبات، كاشف اللوحات، و OCR على صورة اختبار",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Button(
                onClick = onRun,
                enabled = enabled,
                modifier = Modifier.fillMaxWidth().height(46.dp),
            ) {
                if (running) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(17.dp),
                        strokeWidth = 2.dp,
                        color = MaterialTheme.colorScheme.onPrimary,
                    )
                    Spacer(Modifier.width(8.dp))
                    Text("جارٍ القياس...")
                } else {
                    Icon(Icons.Rounded.Speed, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(if (benchmark == null) "تشغيل القياس" else "إعادة القياس", fontWeight = FontWeight.Bold)
                }
            }

            benchmark?.let { result ->
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    InfoChip(result.providerLabel, color = MaterialTheme.colorScheme.primary)
                    InfoChip("${result.runs} جولات", color = MaterialTheme.colorScheme.secondary)
                    InfoChip("${result.vehicles} مركبة / ${result.plates} لوحة", color = PlateAmber)
                }
                val max = result.stages.maxOfOrNull { it.averageMillis }?.coerceAtLeast(1.0) ?: 1.0
                result.stages.forEach { stage ->
                    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                        Row {
                            Text(
                                stage.name,
                                style = MaterialTheme.typography.labelMedium,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                String.format(Locale.US, "%.1f ms", stage.averageMillis),
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                        Box(
                            Modifier
                                .fillMaxWidth()
                                .height(7.dp)
                                .clip(MaterialTheme.shapes.extraSmall)
                                .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.12f)),
                        ) {
                            Box(
                                Modifier
                                    .fillMaxWidth((stage.averageMillis / max).toFloat().coerceIn(0.02f, 1f))
                                    .height(7.dp)
                                    .background(
                                        Brush.horizontalGradient(
                                            listOf(
                                                MaterialTheme.colorScheme.primary.copy(alpha = 0.6f),
                                                MaterialTheme.colorScheme.primary,
                                            ),
                                        ),
                                    ),
                            )
                        }
                    }
                }
                HorizontalTotal(result)
            }
        }
    }
}

@Composable
private fun HorizontalTotal(result: BenchmarkResult) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(MaterialTheme.shapes.small)
            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.08f))
            .padding(10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            "إجمالي المراحل",
            style = MaterialTheme.typography.labelMedium,
            modifier = Modifier.weight(1f),
            fontWeight = FontWeight.SemiBold,
        )
        Text(
            String.format(Locale.US, "%.1f ms", result.totalMillis),
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.ExtraBold,
            color = MaterialTheme.colorScheme.primary,
        )
    }
}

@Composable
private fun SpecCard(
    title: String,
    subtitle: String,
    spec: ModelSpec? = null,
    ocr: OcrSpec? = null,
    extra: String? = null,
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
            Text(
                subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(
                modifier = Modifier.padding(top = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                spec?.let {
                    InfoChip("${it.inputSize}px", color = MaterialTheme.colorScheme.primary)
                    InfoChip("${it.classes.size} فئة", color = MaterialTheme.colorScheme.secondary)
                    InfoChip("NMS ${(it.iouThreshold * 100).roundToInt()}%", color = PlateAmber)
                }
                ocr?.let {
                    InfoChip("${it.width}×${it.height}", color = MaterialTheme.colorScheme.primary)
                    InfoChip("${it.charset.size} رمزاً", color = MaterialTheme.colorScheme.secondary)
                    InfoChip("CTC", color = PlateAmber)
                }
            }
            if (extra != null) {
                Text(
                    extra,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

private fun assetSize(context: Context, file: String?): String? {
    if (file.isNullOrBlank()) return null
    return runCatching {
        val length = context.assets.openFd("models/$file").use { it.length }
        if (length <= 0) null else String.format(Locale.US, "%.1f MB", length / 1024.0 / 1024.0)
    }.getOrNull()
}
