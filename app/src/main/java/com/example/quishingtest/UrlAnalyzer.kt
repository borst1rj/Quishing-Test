package com.example.quishingtest

import java.net.URI

data class RiskResult(
    val url: String,
    val riskScore: Int,
    val riskLevel: String,
    val reasons: List<String>
)

object UrlAnalyzer {

    fun analyze(url: String): RiskResult {

        var score = 0
        val reasons = mutableListOf<String>()

        val lowerUrl = url.lowercase()

        // Check 1: HTTPS
        if (lowerUrl.startsWith("http://")) {
            score += 20
            reasons.add("The website does not use HTTPS.")
        }

        // Check 2: Suspicious keywords
        val suspiciousWords = listOf(
            "login",
            "verify",
            "verification",
            "password",
            "account",
            "secure",
            "bank",
            "update",
            "signin",
            "confirm",
            "wallet"
        )

        val foundWords = suspiciousWords.filter {
            lowerUrl.contains(it)
        }

        if (foundWords.isNotEmpty()) {
            score += 20
            reasons.add(
                "The URL contains potentially sensitive words: " +
                        foundWords.joinToString(", ")
            )
        }

        // Check 3: Very long URL
        if (url.length > 100) {
            score += 15
            reasons.add("The URL is unusually long.")
        }

        // Check 4: Too many subdomains
        try {

            val uri = URI(url)
            val host = uri.host ?: ""

            val parts = host.split(".")

            if (parts.size > 4) {
                score += 15
                reasons.add("The website uses many subdomains.")
            }

        } catch (e: Exception) {
            score += 20
            reasons.add("The URL could not be parsed normally.")
        }

        // Check 5: IP address instead of normal domain
        val ipRegex =
            Regex("""https?://(\d{1,3}\.){3}\d{1,3}""")

        if (ipRegex.containsMatchIn(lowerUrl)) {
            score += 30
            reasons.add("The website uses an IP address instead of a normal domain.")
        }

        // Check 6: @ symbol
        if (url.contains("@")) {
            score += 20
            reasons.add("The URL contains an @ symbol, which can disguise the destination.")
        }

        // Keep score between 0 and 100
        score = score.coerceAtMost(100)

        val level = when {
            score >= 60 -> "HIGH"
            score >= 30 -> "MEDIUM"
            else -> "LOW"
        }

        if (reasons.isEmpty()) {
            reasons.add(
                "No obvious warning signs were detected by the basic checks."
            )
        }

        return RiskResult(
            url = url,
            riskScore = score,
            riskLevel = level,
            reasons = reasons
        )
    }
}