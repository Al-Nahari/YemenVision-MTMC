package com.example.yemenvisionapp.ui.components

import android.graphics.Paint
import android.graphics.RectF
import androidx.compose.foundation.Canvas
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.yemenvisionapp.inference.AnalysisResult
import com.example.yemenvisionapp.inference.Detection
import com.example.yemenvisionapp.inference.ModelManifest
import com.example.yemenvisionapp.inference.PlateReading
import com.example.yemenvisionapp.report.AnalysisReport
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

val VehicleGreen = Color(0xFF3DDC97)
val PlateAmber = Color(0xFFFFC46B)

/** Draws detections over an image preview. */
@Composable
fun DetectionOverlay(
    result: AnalysisResult,
    manifest: ModelManifest?,
    fillCenter: Boolean = false,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier.fillMaxSize()) {
        if (result.imageWidth <= 0 || result.imageHeight <= 0) return@Canvas

        val widthScale = size.width / result.imageWidth
        val heightScale = size.height / result.imageHeight
        val imageScale = if (fillCenter) max(widthScale, heightScale) else min(widthScale, heightScale)
        val offsetX = (size.width - result.imageWidth * imageScale) / 2f
        val offsetY = (size.height - result.imageHeight * imageScale) / 2f

        val labelPaint = Paint().apply {
            isAntiAlias = true
            textSize = 10.sp.toPx()
            color = android.graphics.Color.WHITE
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }
        val labelPadding = 3.dp.toPx()

        fun drawLabel(text: String, x: Float, y: Float, color: Color) {
            val textWidth = labelPaint.measureText(text)
            val textHeight = labelPaint.textSize
            val labelX = x.coerceIn(0f, (size.width - textWidth - labelPadding * 2).coerceAtLeast(0f))
            val labelY = (y - textHeight - labelPadding * 2).coerceAtLeast(0f)
            drawRect(
                color = color.copy(alpha = 0.94f),
                topLeft = Offset(labelX, labelY),
                size = Size(textWidth + labelPadding * 2, textHeight + labelPadding * 2),
            )
            drawContext.canvas.nativeCanvas.drawText(
                text,
                labelX + labelPadding,
                labelY + textHeight + labelPadding * 0.3f,
                labelPaint,
            )
        }

        fun drawBox(box: RectF, color: Color, label: String) {
            val left = offsetX + box.left * imageScale
            val top = offsetY + box.top * imageScale
            val right = offsetX + box.right * imageScale
            val bottom = offsetY + box.bottom * imageScale
            drawRoundRect(
                color = color,
                topLeft = Offset(left, top),
                size = Size((right - left).coerceAtLeast(1f), (bottom - top).coerceAtLeast(1f)),
                cornerRadius = androidx.compose.ui.geometry.CornerRadius(6.dp.toPx()),
                style = Stroke(width = 2.dp.toPx()),
            )
            drawLabel(label, left, top, color)
        }

        for (vehicle in result.vehicles) {
            val label = "${manifest?.labelFor(vehicle.className) ?: vehicle.className} " +
                "${(vehicle.confidence * 100).roundToInt()}%"
            drawBox(vehicle.box, VehicleGreen, label)
        }

        for (plate in result.plates) {
            val label = "${plate.text} ${(plate.textConfidence * 100).roundToInt()}%"
            drawBox(plate.box, PlateAmber, label)
        }
    }
}

/** Draws stored detections over a saved report thumbnail. */
@Composable
fun ReportOverlay(report: AnalysisReport, modifier: Modifier = Modifier) {
    Canvas(modifier.fillMaxSize()) {
        if (report.imageWidth <= 0 || report.imageHeight <= 0) return@Canvas
        val scale = min(size.width / report.imageWidth, size.height / report.imageHeight)
        val offsetX = (size.width - report.imageWidth * scale) / 2f
        val offsetY = (size.height - report.imageHeight * scale) / 2f

        fun box(rect: RectF, color: Color) {
            drawRoundRect(
                color = color,
                topLeft = Offset(offsetX + rect.left * scale, offsetY + rect.top * scale),
                size = Size(
                    (rect.width() * scale).coerceAtLeast(1f),
                    (rect.height() * scale).coerceAtLeast(1f),
                ),
                cornerRadius = androidx.compose.ui.geometry.CornerRadius(3.dp.toPx()),
                style = Stroke(width = 1.5.dp.toPx()),
            )
        }

        report.vehicles.forEach { box(it.box, VehicleGreen) }
        report.plates.forEach { box(it.box, PlateAmber) }
    }
}

@Composable
fun StatTile(
    value: String,
    label: String,
    accent: Color = MaterialTheme.colorScheme.primary,
    modifier: Modifier = Modifier,
) {
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.medium,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(vertical = 14.dp, horizontal = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                value,
                style = MaterialTheme.typography.titleLarge,
                color = accent,
                fontWeight = FontWeight.ExtraBold,
            )
            Text(
                label,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
            )
        }
    }
}

@Composable
fun InfoChip(
    text: String,
    color: Color = MaterialTheme.colorScheme.primary,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(50))
            .background(color.copy(alpha = 0.14f))
            .padding(horizontal = 10.dp, vertical = 4.dp),
    ) {
        Text(
            text,
            style = MaterialTheme.typography.labelSmall,
            color = color,
            fontWeight = FontWeight.SemiBold,
        )
    }
}

@Composable
fun SectionTitle(
    title: String,
    subtitle: String? = null,
    trailing: @Composable (() -> Unit)? = null,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            if (subtitle != null) {
                Text(
                    subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        trailing?.invoke()
    }
}

@Composable
fun ConfidenceBar(
    label: String,
    value: Float,
    color: Color,
    modifier: Modifier = Modifier,
) {
    Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(5.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                label,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                "${(value * 100).roundToInt()}%",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold,
                color = color,
            )
        }
        Box(
            Modifier
                .fillMaxWidth()
                .height(7.dp)
                .clip(RoundedCornerShape(50))
                .background(color.copy(alpha = 0.16f)),
        ) {
            Box(
                Modifier
                    .fillMaxWidth(value.coerceIn(0f, 1f))
                    .height(7.dp)
                    .clip(RoundedCornerShape(50))
                    .background(Brush.horizontalGradient(listOf(color.copy(alpha = 0.7f), color))),
            )
        }
    }
}

@Composable
fun VehicleRow(
    index: Int,
    vehicle: Detection,
    plates: List<PlateReading>,
    manifest: ModelManifest?,
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.medium,
        border = androidx.compose.foundation.BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(13.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .clip(CircleShape)
                    .background(VehicleGreen.copy(alpha = 0.16f)),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    "${index + 1}",
                    fontWeight = FontWeight.ExtraBold,
                    color = VehicleGreen,
                )
            }
            Spacer(Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    manifest?.labelFor(vehicle.className) ?: vehicle.className,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    vehicle.className,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                plates.forEach { plate ->
                    Text(
                        "لوحة: ${plate.text}",
                        style = MaterialTheme.typography.bodySmall,
                        color = PlateAmber,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }
            Text(
                "${(vehicle.confidence * 100).roundToInt()}%",
                style = MaterialTheme.typography.titleMedium,
                color = VehicleGreen,
                fontWeight = FontWeight.ExtraBold,
            )
        }
    }
}

@Composable
fun PlateRow(
    plate: PlateReading,
    vehicleLabel: String?,
    onCopy: (() -> Unit)? = null,
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.tertiaryContainer),
        shape = MaterialTheme.shapes.medium,
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    plate.text,
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.ExtraBold,
                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                )
                Text(
                    buildString {
                        append("قراءة ${(plate.textConfidence * 100).roundToInt()}%")
                        append(" • كشف ${(plate.detectionConfidence * 100).roundToInt()}%")
                        if (vehicleLabel != null) append(" • $vehicleLabel")
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.8f),
                )
            }
            if (onCopy != null) {
                TextButton(onClick = onCopy) {
                    Text(
                        "نسخ",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onTertiaryContainer,
                    )
                }
            }
            Box(
                Modifier
                    .size(34.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.tertiary.copy(alpha = 0.22f)),
                contentAlignment = Alignment.Center,
            ) {
                Text("OCR", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
fun EmptyState(
    title: String,
    description: String,
    modifier: Modifier = Modifier,
) {
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = MaterialTheme.shapes.large,
        border = androidx.compose.foundation.BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column(
            modifier = Modifier.fillMaxWidth().padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            Text(
                description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
