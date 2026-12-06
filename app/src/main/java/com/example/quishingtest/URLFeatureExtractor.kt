
package com.example.quishingtest

import java.net.IDN
import java.net.InetAddress
import java.net.URI
import java.util.Locale
import android.content.Context

object UrlFeatureExtractor {

    // Must exactly match the Python FEATURE_NAMES order.
    val featureNames = listOf(
        "LengthOfURL",
        "DomainLengthOfURL",
        "IsDomainIP",
        "TLDLength",
        "LetterCntInURL",
        "URLLetterRatio",
        "DigitCntInURL",
        "URLDigitRatio",
        "EqualCharCntInURL",
        "QuesMarkCntInURL",
        "AmpCharCntInURL",
        "NumberOfHashtags",
        "HavingPath",
        "PathLength",
        "HavingQuery",
        "HavingFragment",
        "HavingAnchor",
        "HasSSL"
    )


    // --------------------------------------------------
    // PUBLIC SUFFIX LIST
    // --------------------------------------------------

    private var suffixListLoaded = false

    private var exactSuffixes: Set<String> = emptySet()
    private var wildcardSuffixes: Set<String> = emptySet()
    private var exceptionSuffixes: Set<String> = emptySet()

    /**
     * Loads the Public Suffix List exported from the
     * same Python tldextract configuration.
     *
     * Private suffixes are excluded, matching Python's
     * default tldextract behavior.
     */
    @Synchronized
    fun initialize(context: Context) {

        if (suffixListLoaded) return

        val rules = context.assets
            .open("public_suffixes.txt")
            .bufferedReader()
            .useLines { lines ->
                lines.map { it.trim() }
                    .filter {
                        it.isNotEmpty() && !it.startsWith("//")
                    }
                    .toList()
            }

        val exact = mutableSetOf<String>()
        val wildcard = mutableSetOf<String>()
        val exceptions = mutableSetOf<String>()

        for (rule in rules) {

            when {
                rule.startsWith("!") -> {
                    exceptions.add(
                        rule.removePrefix("!")
                            .lowercase(Locale.ROOT)
                    )
                }

                rule.startsWith("*.") -> {
                    wildcard.add(
                        rule.removePrefix("*.")
                            .lowercase(Locale.ROOT)
                    )
                }

                else -> {
                    exact.add(rule.lowercase(Locale.ROOT))
                }
            }
        }

        exactSuffixes = exact
        wildcardSuffixes = wildcard
        exceptionSuffixes = exceptions

        suffixListLoaded = true

        android.util.Log.d(
            "QuishingML",
            "Public suffix list loaded: ${rules.size} rules"
        )
    }

    /**
     * Finds the public suffix of a hostname.
     *
     * Supports:
     * - Exact suffix rules
     * - Wildcard rules (*.ck)
     * - Exception rules (!www.ck)
     *
     * Returns an empty string when no suffix matches.
     */
    private fun getPublicSuffix(hostname: String): String {

        check(suffixListLoaded) {
            "Public suffix list has not been initialized"
        }

        val normalizedHostname = hostname
            .trimEnd('.')
            .lowercase(Locale.ROOT)

        val labels = normalizedHostname
            .split(".")
            .map { label ->
                IDN.toUnicode(label).lowercase(Locale.ROOT)
            }

        if (labels.isEmpty() || labels.any { it.isEmpty() }) {
            return ""
        }

        var bestSuffix = ""

        // Search every possible suffix, starting with
        // the complete hostname and moving rightward.
        for (start in labels.indices) {

            val candidate = labels
                .drop(start)
                .joinToString(".")

            // Exception rules override wildcard rules.
            if (exceptionSuffixes.contains(candidate)) {

                return labels
                    .drop(start + 1)
                    .joinToString(".")
            }

            // Check exact suffix rules.
            if (exactSuffixes.contains(candidate)) {

                if (candidate.length > bestSuffix.length) {
                    bestSuffix = candidate
                }
            }

            // Check wildcard rules.
            // Example: *.ck matches b.ck in a.b.ck.
            if (start > 0 && wildcardSuffixes.contains(candidate)) {

                val wildcardMatch = labels
                    .drop(start - 1)
                    .joinToString(".")

                if (wildcardMatch.length > bestSuffix.length) {
                    bestSuffix = wildcardMatch
                }
            }
        }

        return bestSuffix
    }

    /**
     * Calculates TLDLength using the same public suffix
     * definition as the Python tldextract implementation.
     */
    private fun calculateTldLength(hostname: String): Int {

        return getPublicSuffix(hostname).length
    }


    data class ExtractedFeatures(
        val normalizedUrl: String,
        val values: FloatArray,
        val namedValues: Map<String, Float>
    )


    fun normalizeUrl(rawUrl: String): String {
        var url = rawUrl.trim()

        require(url.isNotEmpty()) {
            "URL is empty"
        }

        // Add HTTPS if the URL does not include a scheme.
        if (!Regex("^[A-Za-z][A-Za-z0-9+.-]*://").containsMatchIn(url)) {
            url = "https://$url"
        }

        var uri = URI(url)

        require(uri.scheme?.lowercase(Locale.ROOT) in listOf("http", "https")) {
            "Only HTTP and HTTPS URLs are supported"
        }

        require(!uri.host.isNullOrBlank()) {
            "URL does not contain a valid hostname"
        }

        // Remove the slash only when the path is exactly "/".
        // Keep trailing slashes on actual webpage paths.
        if (uri.rawPath == "/") {
            val authorityStart = url.indexOf("://") + 3
            val pathStart = url.indexOf('/', authorityStart)

            if (pathStart >= 0) {
                url = url.removeRange(pathStart, pathStart + 1)
            }

            uri = URI(url)
        }

        return url
    }

    private fun getHostname(uri: URI): String {
        return uri.host
            ?.removePrefix("[")
            ?.removeSuffix("]")
            ?.lowercase(Locale.ROOT)
            ?.trimEnd('.')
            ?: throw IllegalArgumentException("Invalid hostname")
    }

    private fun isIpAddress(hostname: String): Boolean {
        // IPv4: verify that all four octets are valid.
        val ipv4Parts = hostname.split(".")

        if (ipv4Parts.size == 4 &&
            ipv4Parts.all {
                it.isNotEmpty() &&
                        it.all(Char::isDigit) &&
                        it.toIntOrNull() in 0..255
            }
        ) {
            return true
        }

        // IPv6: only attempt IP parsing if the hostname contains a colon.
        if (hostname.contains(":")) {
            return try {
                InetAddress.getByName(hostname)
                true
            } catch (_: Exception) {
                false
            }
        }

        return false
    }

    fun extract(rawUrl: String): ExtractedFeatures {

        val url = normalizeUrl(rawUrl)
        val uri = URI(url)

        val hostname = getHostname(uri)
        val ipAddress = isIpAddress(hostname)

        // 1. LengthOfURL
        val urlLength = url.length

        // 2. DomainLengthOfURL
        val domainLength = hostname.length

        // 3. IsDomainIP
        val isDomainIP = if (ipAddress) 1 else 0

        // 4. TLDLength
        val tldLength = if (ipAddress) {
            0
        } else {
            calculateTldLength(hostname)
        }

        // 5. LetterCntInURL
        // Exclude a leading www., matching Python.
        val letterCount = url.count {
            it in 'a'..'z' || it in 'A'..'Z'
        }

        // 6. URLLetterRatio
        val letterRatio = if (urlLength > 0) {
            letterCount.toFloat() / urlLength.toFloat()
        } else {
            0f
        }

        // 7. DigitCntInURL
        val digitCount = url.count {
            it.isDigit()
        }

        // 8. URLDigitRatio
        val digitRatio = if (urlLength > 0) {
            digitCount.toFloat() / urlLength.toFloat()
        } else {
            0f
        }

        // 9-12. Special character counts
        val equalCount = url.count { it == '=' }
        val questionCount = url.count { it == '?' }
        val ampersandCount = url.count { it == '&' }
        val hashtagCount = url.count { it == '#' }

        // 13-14. Path features
        // rawPath preserves percent-encoded characters, like Python urlsplit().path.
        val path = uri.rawPath ?: ""

        val havingPath = if (path.isNotEmpty() && path != "/") 1 else 0
        val pathLength = path.length

        // 15. HavingQuery
        val havingQuery = if (!uri.rawQuery.isNullOrEmpty()) 1 else 0

        // 16. HavingFragment
        val havingFragment = if (!uri.rawFragment.isNullOrEmpty()) 1 else 0

        // 17. HavingAnchor
        val havingAnchor = if (url.contains("@")) 1 else 0

        // 18. HasSSL
        val hasSSL = if (uri.scheme.equals("https", ignoreCase = true)) {
            1
        } else {
            0
        }

        // IMPORTANT: Keep this exact order.
        val values = floatArrayOf(
            urlLength.toFloat(),
            domainLength.toFloat(),
            isDomainIP.toFloat(),
            tldLength.toFloat(),
            letterCount.toFloat(),
            letterRatio,
            digitCount.toFloat(),
            digitRatio,
            equalCount.toFloat(),
            questionCount.toFloat(),
            ampersandCount.toFloat(),
            hashtagCount.toFloat(),
            havingPath.toFloat(),
            pathLength.toFloat(),
            havingQuery.toFloat(),
            havingFragment.toFloat(),
            havingAnchor.toFloat(),
            hasSSL.toFloat()
        )

        require(values.size == 18) {
            "Expected 18 features, received ${values.size}"
        }

        val namedValues = featureNames.zip(values.toList()).toMap()

        return ExtractedFeatures(
            normalizedUrl = url,
            values = values,
            namedValues = namedValues
        )
    }
}
