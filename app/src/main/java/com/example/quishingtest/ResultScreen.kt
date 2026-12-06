
package com.example.quishingtest

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import java.util.Locale

@Composable
fun ResultScreen(
    result: RiskResult,
    onScanAgain: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(24.dp)
            .verticalScroll(rememberScrollState()),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {

        Text(
            text = "Scan Result",
            style = MaterialTheme.typography.headlineLarge,
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(30.dp))

        // Original QR URL
        Text(
            text = "Original QR URL",
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(8.dp))

        Text(text = result.originalUrl)

        Spacer(modifier = Modifier.height(25.dp))

        // Final destination after redirects
        Text(
            text = "Final Destination",
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(8.dp))

        Text(
            text = result.finalUrl,
            style = MaterialTheme.typography.titleMedium
        )

        if (result.originalUrl != result.finalUrl) {
            Spacer(modifier = Modifier.height(15.dp))

            Text(
                text = "⚠ This QR code redirected through another URL " +
                        "before reaching the final destination.",
                fontWeight = FontWeight.Bold
            )
        }

        Spacer(modifier = Modifier.height(30.dp))

        // Risk level
        Text(
            text = "Risk Level",
            style = MaterialTheme.typography.titleLarge
        )

        Spacer(modifier = Modifier.height(8.dp))

        Text(
            text = result.riskLevel,
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(20.dp))

        // ML model trust score
        Text(
            text = "Trust Score",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.Bold
        )

        Text(
            text = result.trustScore?.let { "$it/100" } ?: "Unavailable",
            style = MaterialTheme.typography.headlineMedium
        )

        // ML model phishing probability
        result.phishingProbability?.let { probability ->
            Spacer(modifier = Modifier.height(10.dp))

            Text(
                text = "Estimated Phishing Probability: " +
                        "${String.format(Locale.US, "%.1f", probability * 100f)}%",
                style = MaterialTheme.typography.titleMedium
            )
        }

        Spacer(modifier = Modifier.height(30.dp))

        HorizontalDivider()

        Spacer(modifier = Modifier.height(20.dp))

        // Analysis reasons
        Text(
            text = "Analysis",
            style = MaterialTheme.typography.titleLarge,
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(10.dp))

        if (result.reasons.isEmpty()) {
            Text("No additional warning indicators were detected.")
        } else {
            result.reasons.forEach { reason ->
                Text(
                    text = "• $reason",
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 5.dp)
                )
            }
        }

        Spacer(modifier = Modifier.height(30.dp))

        // Risk-level explanation
        when (result.riskLevel) {
            "HIGH" -> {
                Text(
                    text = "Warning: this URL has indicators of phishing."
                )
            }

            "MEDIUM" -> {
                Text(
                    text = "Caution: this URL has some suspicious indicators."
                )
            }

            "UNKNOWN" -> {
                Text(
                    text = "Unable to determine whether this URL is safe. Use caution."
                )
            }

            "NOT A URL" -> {
                Text(
                    text = "This QR code does not contain a standard web URL."
                )
            }

            "LOW" -> {
                Text(
                    text = "No major warning indicators were detected. " +
                            "Still verify the website before entering sensitive information."
                )
            }
        }

        Spacer(modifier = Modifier.height(30.dp))

        Button(
            onClick = onScanAgain,
            modifier = Modifier.fillMaxWidth()
        ) {
            Text("Scan Another QR Code")
        }

        Spacer(modifier = Modifier.height(20.dp))

        Text(
            text = "QuishingTest performs automated checks only. " +
                    "A high trust score does not guarantee that a website is safe.",
            style = MaterialTheme.typography.bodySmall
        )
    }
}
