package com.example.yemenvisionapp.ui.screens

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.BookmarkAdded
import androidx.compose.material.icons.rounded.BookmarkAdd
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.example.yemenvisionapp.MainViewModel
import com.example.yemenvisionapp.UiState
import com.example.yemenvisionapp.inference.AnalysisResult
import com.example.yemenvisionapp.inference.ModelManifest
import com.example.yemenvisionapp.ui.components.DetectionOverlay
import com.example.yemenvisionapp.ui.components.EmptyState
import com.example.yemenvisionapp.ui.components.InfoChip
import com.example.yemenvisionapp.ui.components.PlateAmber
import com.example.yemenvisionapp.ui.components.PlateRow
import com.example.yemenvisionapp.ui.components.SectionTitle
import com.example.yemenvisionapp.ui.components.StatTile
import com.example.yemenvisionapp.ui.components.VehicleGreen
import com.example.yemenvisionapp.ui.components.VehicleRow

@Composable
fun AnalyzeScreen(state: UiState, viewModel: MainViewModel) {
    val context = LocalContext.current
    val galleryLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) viewModel.analyze(uri)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        GalleryHero(
            enabled = !state.isAnalyzing,
            onClick = {
                try {
                    galleryLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly),
                    )
                } catch (t: Throwable) {
                    Toast.makeText(context, "تعذر فتح المعرض: ${t.message}", Toast.LENGTH_LONG).show()
                }
            },
        )

        if (state.isLoadingModels || state.isAnalyzing) {
            LoadingCard(state)
        }

        state.error?.let { message ->
            ErrorCard(message = message, onRetry = viewModel::retry)
        }

        val preview = state.preview
        if (preview == null) {
            EmptyState(
                title = "لا توجد صورة بعد",
                description = "اختر صورة من المعرض أو التقط صورة من تبويب الكاميرا. سيتم كشف المركبات واللوحات وقراءة النصوص محلياً.",
                modifier = Modifier.fillMaxWidth(),
            )
        } else {
            PreviewCard(state)
            val result = state.result
            if (result != null) {
                ResultActions(state, viewModel)
                ResultStats(result, state.manifest)
                ResultsList(result, state.manifest, context)
            }
        }

        Footer()
    }
}

@Composable
private fun GalleryHero(enabled: Boolean, onClick: () -> Unit) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.extraLarge,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(enabled = enabled, onClick = onClick)
                .padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(54.dp)
                        .clip(CircleShape)
                        .background(
                            Brush.linearGradient(
                                listOf(
                                    MaterialTheme.colorScheme.primary.copy(alpha = 0.22f),
                                    MaterialTheme.colorScheme.secondary.copy(alpha = 0.22f),
                                ),
                            ),
                        ),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        Icons.Rounded.PhotoLibrary,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(28.dp),
                    )
                }
                Spacer(Modifier.width(13.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        "تحليل صورة كاملة الدقة",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        "كشف + فحص داخل المركبات + قراءة لوحات",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Icon(
                    Icons.Rounded.AutoAwesome,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.tertiary,
                )
            }
            Button(
                onClick = onClick,
                enabled = enabled,
                modifier = Modifier.fillMaxWidth().height(50.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.primary,
                    contentColor = MaterialTheme.colorScheme.onPrimary,
                ),
            ) {
                Icon(Icons.Rounded.PhotoLibrary, contentDescription = null, modifier = Modifier.size(19.dp))
                Spacer(Modifier.width(8.dp))
                Text("اختيار صورة من المعرض", fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun LoadingCard(state: UiState) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.5.dp)
            Spacer(Modifier.width(12.dp))
            Column {
                Text(
                    when {
                        state.isLoadingModels -> "جارٍ تجهيز النماذج على الجهاز..."
                        else -> "جارٍ تحليل الصورة بدقة كاملة..."
                    },
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    if (state.isLoadingModels) {
                        "أول تحميل ينسخ النماذج إلى التخزين الداخلي"
                    } else {
                        "مركبات ← لوحات ← OCR"
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun ErrorCard(message: String, onRetry: () -> Unit) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
        shape = MaterialTheme.shapes.large,
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                message,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onErrorContainer,
            )
            TextButton(onClick = onRetry) {
                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(17.dp))
                Spacer(Modifier.width(5.dp))
                Text("إعادة المحاولة", fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun PreviewCard(state: UiState) {
    val preview = state.preview ?: return
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.extraLarge,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Column {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(330.dp)
                    .background(Color(0xFF0A0F18)),
            ) {
                Image(
                    bitmap = preview.asImageBitmap(),
                    contentDescription = "الصورة المحللة",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Fit,
                )
                state.result?.let { result ->
                    DetectionOverlay(result, state.manifest)
                }
                Row(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(10.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    ImageChip("صورة")
                    if (state.result != null) {
                        ImageChip(
                            "${state.result.vehicles.size} مركبة",
                            accent = VehicleGreen,
                        )
                    }
                }
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 15.dp, vertical = 11.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    "${preview.width} × ${preview.height}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.weight(1f))
                state.result?.let { result ->
                    Text(
                        "${result.inferenceMillis} مللي ثانية",
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
            }
        }
    }
}

@Composable
private fun ImageChip(text: String, accent: Color = Color.White) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(50))
            .background(Color(0xCC0A0F18))
            .padding(horizontal = 9.dp, vertical = 4.dp),
    ) {
        Text(
            text,
            style = MaterialTheme.typography.labelSmall,
            color = accent,
            fontWeight = FontWeight.SemiBold,
        )
    }
}

@Composable
private fun ResultActions(state: UiState, viewModel: MainViewModel) {
    val context = LocalContext.current
    val result = state.result ?: return
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(9.dp),
    ) {
        OutlinedButton(
            onClick = { shareResult(context, result, state.manifest, state.activeProvider) },
            modifier = Modifier.weight(1f).height(48.dp),
        ) {
            Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text("مشاركة", fontWeight = FontWeight.SemiBold)
        }
        val saved = state.lastSavedReportId != null
        Button(
            onClick = { viewModel.saveCurrentReport() },
            modifier = Modifier.weight(1f).height(48.dp),
            enabled = !saved,
        ) {
            Icon(
                if (saved) Icons.Rounded.BookmarkAdded else Icons.Rounded.BookmarkAdd,
                contentDescription = null,
                modifier = Modifier.size(18.dp),
            )
            Spacer(Modifier.width(6.dp))
            Text(if (saved) "محفوظ" else "حفظ التقرير", fontWeight = FontWeight.Bold)
        }
    }
    if (state.settings.autoSaveReports && state.lastSavedReportId != null) {
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            InfoChip("تم الحفظ تلقائياً في التقارير", color = VehicleGreen)
            InfoChip("بدون إنترنت", color = MaterialTheme.colorScheme.secondary)
        }
    }
}

@Composable
private fun ResultStats(result: AnalysisResult, manifest: ModelManifest?) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            StatTile(
                value = result.vehicles.size.toString(),
                label = "مركبة",
                accent = VehicleGreen,
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = result.plates.size.toString(),
                label = "لوحة",
                accent = PlateAmber,
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = "${result.inferenceMillis}",
                label = "مللي ثانية",
                accent = MaterialTheme.colorScheme.secondary,
                modifier = Modifier.weight(1f),
            )
        }
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            InfoChip(
                manifest?.let { "${it.vehicleDetector.classes.size} فئة" } ?: "YOLO",
                color = MaterialTheme.colorScheme.primary,
            )
            InfoChip("فحص داخل المركبات", color = MaterialTheme.colorScheme.secondary)
            InfoChip("OCR", color = PlateAmber)
        }
    }
}

@Composable
private fun ResultsList(
    result: AnalysisResult,
    manifest: ModelManifest?,
    context: Context,
) {
    SectionTitle(
        title = "المركبات المكتشفة",
        subtitle = "نوع المركبة وثقة الكشف",
        trailing = { InfoChip(result.vehicles.size.toString(), VehicleGreen) },
    )
    if (result.vehicles.isEmpty()) {
        EmptyState(
            title = "لا مركبات",
            description = "لم يكتشف النموذج أي مركبة في هذه الصورة. جرّب صورة أوضح أو خفّض عتبة الثقة من تبويب النماذج.",
            modifier = Modifier.fillMaxWidth(),
        )
    } else {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            result.vehicles.forEachIndexed { index, vehicle ->
                VehicleRow(
                    index = index,
                    vehicle = vehicle,
                    plates = result.plates.filter { it.vehicleIndex == index },
                    manifest = manifest,
                )
            }
        }
    }

    SectionTitle(
        title = "اللوحات المقروءة",
        subtitle = "نص اللوحة وثقة القراءة",
        trailing = { InfoChip(result.plates.size.toString(), PlateAmber) },
    )
    if (result.plates.isEmpty()) {
        EmptyState(
            title = "لا لوحات",
            description = "لم تُقرأ لوحات في هذه الصورة. جرّب صورة أقرب أو استخدم النموذج الدقيق مع تفعيل الفحص العميق.",
            modifier = Modifier.fillMaxWidth(),
        )
    } else {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            result.plates.forEach { plate ->
                val vehicle = plate.vehicleIndex?.let { result.vehicles.getOrNull(it) }
                PlateRow(
                    plate = plate,
                    vehicleLabel = vehicle?.let { manifest?.labelFor(it.className) ?: it.className },
                    onCopy = {
                        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        clipboard.setPrimaryClip(ClipData.newPlainText("plate", plate.text))
                        Toast.makeText(context, "تم نسخ: ${plate.text}", Toast.LENGTH_SHORT).show()
                    },
                )
            }
        }
    }
}

@Composable
private fun Footer() {
    Text(
        "جميع المراحل تعمل داخل الهاتف عبر ONNX Runtime — لا يغادر أي إطار الجهاز.",
        modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp),
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        textAlign = TextAlign.Center,
    )
}

private fun shareResult(
    context: Context,
    result: AnalysisResult,
    manifest: ModelManifest?,
    provider: String?,
) {
    val text = buildString {
        appendLine("تقرير يمن فيجن — تحليل على الجهاز")
        appendLine("النموذج: ${manifest?.vehicleDetector?.classes?.size ?: "?"} فئة")
        appendLine("المحرك: ${provider ?: "CPU"}")
        appendLine("زمن الاستدلال: ${result.inferenceMillis} مللي ثانية")
        appendLine("الأبعاد: ${result.imageWidth} × ${result.imageHeight}")
        appendLine()
        appendLine("المركبات (${result.vehicles.size}):")
        result.vehicles.forEach { vehicle ->
            appendLine("• ${manifest?.labelFor(vehicle.className) ?: vehicle.className} — ${(vehicle.confidence * 100).toInt()}%")
        }
        appendLine()
        appendLine("اللوحات (${result.plates.size}):")
        result.plates.forEach { plate ->
            appendLine("• ${plate.text} — قراءة ${(plate.textConfidence * 100).toInt()}% / كشف ${(plate.detectionConfidence * 100).toInt()}%")
        }
        appendLine()
        append("كل المعالجة نُفذت محلياً على الهاتف.")
    }
    val intent = Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"
        putExtra(Intent.EXTRA_SUBJECT, "تقرير يمن فيجن")
        putExtra(Intent.EXTRA_TEXT, text)
    }
    context.startActivity(Intent.createChooser(intent, "مشاركة التقرير"))
}
