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

        Text(
            text = "Detected URL:",
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(8.dp))

        Text(text = result.url)

        Spacer(modifier = Modifier.height(30.dp))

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

        Spacer(modifier = Modifier.height(10.dp))

        Text(
            text = "Risk Score: ${result.riskScore}/100",
            style = MaterialTheme.typography.titleMedium
        )

        Spacer(modifier = Modifier.height(30.dp))

        HorizontalDivider()

        Spacer(modifier = Modifier.height(20.dp))

        Text(
            text = "Analysis",
            style = MaterialTheme.typography.titleLarge,
            fontWeight = FontWeight.Bold
        )

        Spacer(modifier = Modifier.height(15.dp))

        result.reasons.forEach { reason ->

            Text(
                text = "• $reason",
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 5.dp)
            )
        }

        Spacer(modifier = Modifier.height(30.dp))

        if (result.riskLevel == "HIGH") {

            Text(
                text = "⚠ Warning: This URL contains multiple risk indicators. " +
                        "Avoid entering passwords or personal information unless " +
                        "you have independently verified the website.",
                fontWeight = FontWeight.Bold
            )

            Spacer(modifier = Modifier.height(30.dp))
        }

        Button(
            onClick = onScanAgain,
            modifier = Modifier.fillMaxWidth()
        ) {
            Text("Scan Another QR Code")
        }

        Spacer(modifier = Modifier.height(20.dp))

        Text(
            text = "QuishingsTestApp performs automated checks only. A low risk score does not guarantee that a website is safe.",
            style = MaterialTheme.typography.bodySmall
        )
    }
}