package com.example.quishingtest

import android.os.Bundle
import kotlinx.coroutines.launch
import java.net.URI
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MaterialTheme.typography
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.tooling.preview.Preview
import com.example.quishingtest.ui.theme.QuishingTestTheme
import androidx.compose.runtime.rememberCoroutineScope
import kotlinx.coroutines.launch
import androidx.compose.ui.platform.LocalContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            QuishingTestTheme {
                QuishingTestApp()
            }
        }
    }
}

    @Composable
    fun QuishingTestApp() {

        val scope = rememberCoroutineScope()

        var currentScreen by remember {
            mutableStateOf("home")
        }
        var scanResult by remember {
            mutableStateOf<RiskResult?>(null)
        }
        val coroutineScope = rememberCoroutineScope()

        var isResolving by remember {
            mutableStateOf(false)
        }
        val context = LocalContext.current

        when (currentScreen) {

            "home" -> {
                HomeScreen(
                    onStartScanning = {
                        currentScreen = "scanner"
                    }
                )
            }

            "scanner" -> {
                ScannerScreen { qrContents ->

                    val urlToResolve = if (
                        qrContents.startsWith("http://", ignoreCase = true) ||
                        qrContents.startsWith("https://", ignoreCase = true)
                    ) {
                        qrContents
                    } else {
                        "https://$qrContents"
                    }

                    val isWebUrl = try {
                        val uri = URI(urlToResolve)
                        (uri.scheme.equals("http", ignoreCase = true) ||
                                uri.scheme.equals("https", ignoreCase = true)) &&
                                !uri.host.isNullOrBlank()
                    } catch (e: Exception) {
                        false
                    }

                    if (!isWebUrl) {
                        scanResult = RiskResult(
                            originalUrl = qrContents,
                            finalUrl = qrContents,
                            trustScore = null,
                            riskLevel = "NOT A URL",
                            reasons = listOf(
                                "The QR code does not contain a valid web address."
                            )
                        )

                        currentScreen = "result"

                    } else {
                        scope.launch {
                            val resolved =
                                UrlResolver.resolveUrl(urlToResolve)

                            android.util.Log.d(
                                "QuishingTest",
                                "Original URL: ${resolved.originalUrl}"
                            )

                            android.util.Log.d(
                                "QuishingTest",
                                "Final URL: ${resolved.finalUrl}"
                            )

                            android.util.Log.d(
                                "QuishingTest",
                                "Resolution successful: ${resolved.success}"
                            )

                            android.util.Log.d(
                                "QuishingTest",
                                "Resolution error: ${resolved.errorMessage}"
                            )

                            val finalUrl = resolved.finalUrl

                            scanResult = UrlAnalyzer.analyze(
                                context = context,
                                originalUrl = urlToResolve,
                                finalUrl = finalUrl
                            )

                            currentScreen = "result"
                        }
                    }
                }
            }

            "result" -> {
                scanResult?.let { result ->
                    ResultScreen(result = result,
                        onScanAgain = {
                            scanResult = null
                            currentScreen = "scanner"
                        }
                    )
                }
            }
        }
    }

    @Composable
    fun ResolvingScreen() {

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(30.dp),

            horizontalAlignment =
                Alignment.CenterHorizontally,

            verticalArrangement =
                Arrangement.Center
        ) {

            CircularProgressIndicator()

            Spacer(
                modifier = Modifier.height(25.dp)
            )

            Text(
                text = "Checking QR destination...",
                style = MaterialTheme.typography.titleLarge
            )

            Spacer(
                modifier = Modifier.height(10.dp)
            )

            Text(
                text =
                    "Following redirects and analyzing the destination."
            )
        }
    }

    @Composable
    fun HomeScreen(
        onStartScanning: () -> Unit
    ) {

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(30.dp),

            horizontalAlignment =
                Alignment.CenterHorizontally,

            verticalArrangement =
                Arrangement.Center
        ) {

            Text(
                text = "QuishingTestApp",
                style = typography.headlineLarge,
                fontWeight = FontWeight.Bold
            )

            Spacer(
                modifier = Modifier.height(15.dp)
            )

            Text(
                text = "QR Code Phishing Protection",
                style = typography.titleMedium
            )

            Spacer(
                modifier = Modifier.height(40.dp)
            )

            Text(
                text =
                    "Scan a QR code before opening it. QuishingTestApp will inspect URLs for common phishing warning signs."
            )

            Spacer(
                modifier = Modifier.height(40.dp)
            )

            Button(
                onClick = onStartScanning,
                modifier = Modifier.fillMaxWidth()
            ) {

                Text("Scan QR Code")
            }

            Spacer(
                modifier = Modifier.height(25.dp)
            )

            Text(
                text =
                    "QuishingTestApp cannot guarantee that a website is safe. Always verify sensitive websites independently.",
                style = typography.bodySmall
            )
        }
    }
