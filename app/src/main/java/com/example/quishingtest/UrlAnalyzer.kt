
package com.example.quishingtest

import android.content.Context
import android.util.Log
import java.net.URI
import java.util.Locale

data class RiskResult(
    val originalUrl: String,
    val finalUrl: String,
    val trustScore: Int?,
    val riskLevel: String,
    val reasons: List<String>,
    val phishingProbability: Float? = null
)

object UrlAnalyzer {

    fun analyze(
        context: Context,
        originalUrl: String,
        finalUrl: String
    ): RiskResult {

        val reasons = mutableListOf<String>()
        val url = finalUrl.trim()
        val lowerUrl = url.lowercase(Locale.ROOT)

        // ---------------------------------------------
        // Basic URL warning checks
        // ---------------------------------------------

        if (!lowerUrl.startsWith("https://")) {
            reasons.add("The destination does not use HTTPS.")
        }

        val suspiciousWords = listOf(
            "login", "verify", "verification", "password",
            "account", "secure", "bank", "update", "signin",
            "confirm", "wallet"
        )

        val foundWords = suspiciousWords.filter {
            lowerUrl.contains(it)
        }

        if (foundWords.isNotEmpty()) {
            reasons.add(
                "The URL contains potentially sensitive words: " +
                        foundWords.joinToString(", ")
            )
        }

        if (url.length > 100) {
            reasons.add("The URL is unusually long.")
        }

        try {
            val uri = URI(url)
            val host = uri.host.orEmpty()
            val parts = host.split(".")

            if (parts.size > 4) {
                reasons.add("The website uses many hostname labels.")
            }
        } catch (_: Exception) {
            reasons.add("The URL could not be parsed normally.")
        }

        if (url.contains("@")) {
            reasons.add(
                "The URL contains an @ symbol, which can disguise the destination."
            )
        }

        if (originalUrl.trim() != url) {
            reasons.add(
                "The QR URL redirected to a different destination."
            )
        }

        // ---------------------------------------------
        // Machine-learning analysis
        // ---------------------------------------------

        return try {

            Log.d("QuishingML", "Original URL: $originalUrl")
            Log.d("QuishingML", "Final URL analyzed: $url")

            // Create the model and predict using the final URL.
            QuishingModel(context).use { model ->

                val prediction = model.predict(url)

                Log.d(
                    "QuishingML",
                    "Phishing probability: ${prediction.phishingProbability}"
                )

                Log.d(
                    "QuishingML",
                    "Trust score: ${prediction.trustScore}"
                )

                // Determine risk level from phishing probability.
                val level = when {
                    prediction.phishingProbability >= 0.70f -> "HIGH"
                    prediction.phishingProbability >= 0.30f -> "MEDIUM"
                    else -> "LOW"
                }

                if (reasons.isEmpty()) {
                    reasons.add(
                        "The basic checks found no obvious URL warning signs."
                    )
                }

                reasons.add(
                    "The model's estimated phishing probability is " +
                            "${"%.1f".format(Locale.US,
                                prediction.phishingProbability * 100f)}%."
                )

                RiskResult(
                    originalUrl = originalUrl,
                    finalUrl = url,
                    trustScore = prediction.trustScore,
                    riskLevel = level,
                    reasons = reasons,
                    phishingProbability = prediction.phishingProbability
                )
            }

        } catch (e: Exception) {

            Log.e(
                "QuishingML",
                "Machine-learning analysis failed.",
                e
            )

            reasons.add(
                "The ML analysis could not complete: " +
                        (e.message ?: "unknown error")
            )

            RiskResult(
                originalUrl = originalUrl,
                finalUrl = url,
                trustScore = null,
                riskLevel = "UNKNOWN",
                reasons = reasons,
                phishingProbability = null
            )
        }
    }
}
