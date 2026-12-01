package com.example.yemenvisionapp.ui.screens

import android.content.Context
import android.content.Intent
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.Insights
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.yemenvisionapp.MainViewModel
import com.example.yemenvisionapp.UiState
import com.example.yemenvisionapp.report.AnalysisReport
import com.example.yemenvisionapp.report.ReportPlate
import com.example.yemenvisionapp.report.ReportStore
import com.example.yemenvisionapp.ui.components.ConfidenceBar
import com.example.yemenvisionapp.ui.components.EmptyState
import com.example.yemenvisionapp.ui.components.InfoChip
import com.example.yemenvisionapp.ui.components.PlateAmber
import com.example.yemenvisionapp.ui.components.ReportOverlay
import com.example.yemenvisionapp.ui.components.SectionTitle
import com.example.yemenvisionapp.ui.components.StatTile
import com.example.yemenvisionapp.ui.components.VehicleGreen
import java.text.DateFormat
import java.util.Date

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ReportsScreen(state: UiState, viewModel: MainViewModel) {
    val context = LocalContext.current
    val reports = state.reports
    var selected by remember { mutableStateOf<AnalysisReport?>(null) }
    var confirmClear by remember { mutableStateOf(false) }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        item { ReportsHero(reportCount = reports.size) }

        if (reports.isEmpty()) {
            item {
                EmptyState(
                    title = "لا توجد تقارير محفوظة",
                    description = "كل تحليل يُحفظ تلقائياً هنا مع الصورة المصغرة والإحصاءات ونصوص اللوحات. يمكنك مشاركة أي تقرير أو حذفه.",
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        } else {
            item { AggregateSummary(reports) }
            item { DistributionCard(reports) }
            item {
                SectionTitle(
                    title = "سجل التحليلات",
                    subtitle = "أحدث ${reports.size} تقرير — اضغط للتفاصيل",
                    trailing = {
                        IconButton(onClick = { confirmClear = true }) {
                            Icon(
                                Icons.Rounded.DeleteSweep,
                                contentDescription = "حذف كل التقارير",
                                tint = MaterialTheme.colorScheme.error,
                            )
                        }
                    },
                )
            }
            items(reports, key = { it.id }) { report ->
                ReportCard(report = report, onClick = { selected = report })
            }
        }

        item {
            Text(
                "التقارير محفوظة داخل مساحة التطبيق الخاصة، ولا تُرفع إلى أي خادم.",
                modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center,
            )
        }
    }

    if (selected != null) {
        ReportDetailSheet(
            report = selected!!,
            onDismiss = { selected = null },
            onDelete = {
                val report = selected
                selected = null
                if (report != null) viewModel.deleteReport(report)
            },
        )
    }

    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text("حذف كل التقارير؟") },
            text = { Text("سيتم حذف ${reports.size} تقريراً مع الصور المصغرة نهائياً. لا يمكن التراجع.") },
            confirmButton = {
                TextButton(
                    onClick = {
                        confirmClear = false
                        viewModel.clearReports()
                    },
                ) {
                    Text("حذف الكل", color = MaterialTheme.colorScheme.error, fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) { Text("إلغاء") }
            },
        )
    }
}

@Composable
private fun ReportsHero(reportCount: Int) {
    Card(
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(20.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(58.dp)
                    .clip(CircleShape)
                    .background(
                        Brush.linearGradient(
                            listOf(
                                MaterialTheme.colorScheme.primary.copy(alpha = 0.25f),
                                MaterialTheme.colorScheme.secondary.copy(alpha = 0.25f),
                            ),
                        ),
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    Icons.Rounded.Insights,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onPrimaryContainer,
                    modifier = Modifier.size(30.dp),
                )
            }
            Spacer(Modifier.width(14.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    "مركز التقارير",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.ExtraBold,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                )
                Text(
                    if (reportCount == 0) {
                        "سيظهر هنا كل تحليل تلقائياً"
                    } else {
                        "$reportCount تقرير محفوظ على الجهاز"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.8f),
                )
            }
        }
    }
}

@Composable
private fun AggregateSummary(reports: List<AnalysisReport>) {
    val vehicles = remember(reports) { reports.sumOf { it.vehicles.size } }
    val plates = remember(reports) { reports.sumOf { it.plates.size } }
    val avgOcr = remember(reports) {
        val all = reports.flatMap { it.plates }
        if (all.isEmpty()) 0f else all.map { it.textConfidence }.average().toFloat()
    }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            StatTile(
                value = reports.size.toString(),
                label = "تقرير",
                accent = MaterialTheme.colorScheme.primary,
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = vehicles.toString(),
                label = "مركبة",
                accent = VehicleGreen,
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = plates.toString(),
                label = "لوحة",
                accent = PlateAmber,
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = "${(avgOcr * 100).toInt()}%",
                label = "متوسط OCR",
                accent = MaterialTheme.colorScheme.secondary,
                modifier = Modifier.weight(1f),
            )
        }
    }
}

@Composable
private fun DistributionCard(reports: List<AnalysisReport>) {
    val distribution = remember(reports) {
        reports
            .flatMap { report -> report.vehicles.map { it.label } }
            .groupingBy { it }
            .eachCount()
            .entries
            .sortedByDescending { it.value }
            .take(6)
    }
    if (distribution.isEmpty()) return

    val max = distribution.maxOf { it.value }.coerceAtLeast(1)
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
            SectionTitle(
                title = "توزيع المركبات",
                subtitle = "أكثر الفئات ظهوراً في تقاريرك",
            )
            distribution.forEach { (label, count) ->
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            label,
                            style = MaterialTheme.typography.labelMedium,
                            modifier = Modifier.weight(1f),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            count.toString(),
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = VehicleGreen,
                        )
                    }
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .height(8.dp)
                            .clip(MaterialTheme.shapes.extraSmall)
                            .background(VehicleGreen.copy(alpha = 0.13f)),
                    ) {
                        Box(
                            Modifier
                                .fillMaxWidth(count.toFloat() / max)
                                .height(8.dp)
                                .background(
                                    Brush.horizontalGradient(
                                        listOf(VehicleGreen.copy(alpha = 0.65f), VehicleGreen),
                                    ),
                                ),
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ReportCard(report: AnalysisReport, onClick: () -> Unit) {
    val context = LocalContext.current
    val thumbnail = remember(report.id, report.thumbnail) {
        ReportStore.loadThumbnail(context, report.thumbnail)
    }
    Card(
        modifier = Modifier.fillMaxWidth().clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(11.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .width(104.dp)
                    .height(78.dp)
                    .clip(MaterialTheme.shapes.medium)
                    .background(Color(0xFF0A0F18)),
            ) {
                if (thumbnail != null) {
                    Image(
                        bitmap = thumbnail.asImageBitmap(),
                        contentDescription = null,
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Fit,
                    )
                    ReportOverlay(report)
                } else {
                    Box(
                        Modifier.fillMaxSize(),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            "YV",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.ExtraBold,
                            color = MaterialTheme.colorScheme.primary.copy(alpha = 0.5f),
                        )
                    }
                }
            }
            Spacer(Modifier.width(12.dp))
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                Text(
                    formatDate(report.timestamp),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    "${report.vehicles.size} مركبات • ${report.plates.size} لوحات",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                )
                val firstPlate = report.plates.firstOrNull()
                if (firstPlate != null) {
                    Text(
                        firstPlate.text,
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Bold,
                        color = PlateAmber,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                } else {
                    Text(
                        report.detectorLabel,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    InfoChip(
                        if (report.source == "camera") "كاميرا" else "معرض",
                        color = MaterialTheme.colorScheme.secondary,
                    )
                    InfoChip("${report.inferenceMillis} ms", color = MaterialTheme.colorScheme.primary)
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ReportDetailSheet(
    report: AnalysisReport,
    onDismiss: () -> Unit,
    onDelete: () -> Unit,
) {
    val context = LocalContext.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val thumbnail = remember(report.id, report.thumbnail) {
        ReportStore.loadThumbnail(context, report.thumbnail)
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = MaterialTheme.colorScheme.surface,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp)
                .padding(bottom = 30.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(230.dp)
                    .clip(MaterialTheme.shapes.large)
                    .background(Color(0xFF0A0F18)),
            ) {
                if (thumbnail != null) {
                    Image(
                        bitmap = thumbnail.asImageBitmap(),
                        contentDescription = "صورة التقرير",
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Fit,
                    )
                }
                ReportOverlay(report)
                Row(
                    modifier = Modifier.padding(10.dp),
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    DetailChip(if (report.source == "camera") "كاميرا" else "معرض")
                    DetailChip("${report.imageWidth} × ${report.imageHeight}")
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        "تقرير التحليل",
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.ExtraBold,
                    )
                    Text(
                        formatDate(report.timestamp),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                IconButton(onClick = onDelete) {
                    Icon(
                        Icons.Rounded.DeleteOutline,
                        contentDescription = "حذف التقرير",
                        tint = MaterialTheme.colorScheme.error,
                    )
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                StatTile(
                    value = report.vehicles.size.toString(),
                    label = "مركبة",
                    accent = VehicleGreen,
                    modifier = Modifier.weight(1f),
                )
                StatTile(
                    value = report.plates.size.toString(),
                    label = "لوحة",
                    accent = PlateAmber,
                    modifier = Modifier.weight(1f),
                )
                StatTile(
                    value = report.inferenceMillis.toString(),
                    label = "مللي ثانية",
                    accent = MaterialTheme.colorScheme.secondary,
                    modifier = Modifier.weight(1f),
                )
            }

            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                InfoChip(report.detectorLabel, color = MaterialTheme.colorScheme.primary)
                InfoChip(report.provider, color = MaterialTheme.colorScheme.secondary)
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

            Text(
                "المركبات (${report.vehicles.size})",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            if (report.vehicles.isEmpty()) {
                Text(
                    "لم تُسجل مركبات.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                report.vehicles.forEach { vehicle ->
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        ConfidenceBar(
                            label = vehicle.label,
                            value = vehicle.confidence,
                            color = VehicleGreen,
                        )
                        Text(
                            vehicle.className,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            Text(
                "اللوحات (${report.plates.size})",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            if (report.plates.isEmpty()) {
                Text(
                    "لم تُقرأ لوحات.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                report.plates.forEach { plate ->
                    val vehicleLabel = plate.vehicleIndex?.let { report.vehicles.getOrNull(it)?.label }
                    ReportPlateCard(plate, vehicleLabel)
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(9.dp),
            ) {
                OutlinedButton(
                    onClick = {
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = "text/plain"
                            putExtra(Intent.EXTRA_SUBJECT, "تقرير يمن فيجن")
                            putExtra(Intent.EXTRA_TEXT, report.toShareText())
                        }
                        context.startActivity(Intent.createChooser(intent, "مشاركة التقرير"))
                    },
                    modifier = Modifier.weight(1f).height(48.dp),
                ) {
                    Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("مشاركة", fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }
}

@Composable
private fun ReportPlateCard(plate: ReportPlate, vehicleLabel: String?) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.tertiaryContainer),
        shape = MaterialTheme.shapes.medium,
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(3.dp),
        ) {
            Text(
                plate.text,
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.ExtraBold,
                color = MaterialTheme.colorScheme.onTertiaryContainer,
            )
            Text(
                buildString {
                    append("قراءة ${(plate.textConfidence * 100).toInt()}%")
                    append(" • كشف ${(plate.detectionConfidence * 100).toInt()}%")
                    if (vehicleLabel != null) append(" • $vehicleLabel")
                },
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.8f),
            )
        }
    }
}

@Composable
private fun DetailChip(text: String) {
    Box(
        modifier = Modifier
            .clip(MaterialTheme.shapes.small)
            .background(Color(0xCC0A0F18))
            .padding(horizontal = 8.dp, vertical = 4.dp),
    ) {
        Text(
            text,
            style = MaterialTheme.typography.labelSmall,
            color = Color.White,
            fontWeight = FontWeight.SemiBold,
        )
    }
}

private fun formatDate(timestamp: Long): String =
    DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT)
        .format(Date(timestamp))
