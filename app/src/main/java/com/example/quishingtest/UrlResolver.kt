
package com.example.quishingtest

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.util.Locale

data class ResolvedUrl(
    val originalUrl: String,
    val finalUrl: String,
    val redirectCount: Int,
    val success: Boolean,
    val errorMessage: String? = null
)

object UrlResolver {

    suspend fun resolveUrl(
        originalUrl: String,
        maxRedirects: Int = 10
    ): ResolvedUrl = withContext(Dispatchers.IO) {

        var currentUrl = originalUrl.trim()
        var redirectCount = 0

        try {

            require(maxRedirects >= 0) {
                "Maximum redirects cannot be negative."
            }

            // Add HTTPS if the URL does not specify a scheme.
            if (!currentUrl.contains("://")) {
                currentUrl = "https://$currentUrl"
            }

            // Validate the initial URL.
            validateWebUrl(currentUrl)

            // Keep track of visited URLs to detect redirect loops.
            val visitedUrls = mutableSetOf<String>()

            while (true) {

                val normalizedCurrent = currentUrl
                    .lowercase(Locale.ROOT)

                if (!visitedUrls.add(normalizedCurrent)) {
                    return@withContext ResolvedUrl(
                        originalUrl = originalUrl,
                        finalUrl = currentUrl,
                        redirectCount = redirectCount,
                        success = false,
                        errorMessage = "Redirect loop detected."
                    )
                }

                val connection = URL(currentUrl)
                    .openConnection() as HttpURLConnection

                try {

                    connection.requestMethod = "GET"
                    connection.instanceFollowRedirects = false
                    connection.connectTimeout = 10000
                    connection.readTimeout = 10000

                    connection.setRequestProperty(
                        "User-Agent",
                        "Mozilla/5.0 (Linux; Android 11) " +
                                "AppleWebKit/537.36 Chrome/120.0 Mobile Safari/537.36"
                    )

                    connection.setRequestProperty(
                        "Range",
                        "bytes=0-0"
                    )

                    val responseCode = connection.responseCode

                    // Handle redirects.
                    if (responseCode in 300..399) {

                        val location =
                            connection.getHeaderField("Location")

                        if (location.isNullOrBlank()) {
                            return@withContext ResolvedUrl(
                                originalUrl = originalUrl,
                                finalUrl = currentUrl,
                                redirectCount = redirectCount,
                                success = false,
                                errorMessage =
                                    "The server returned a redirect without a destination."
                            )
                        }

                        if (redirectCount >= maxRedirects) {
                            return@withContext ResolvedUrl(
                                originalUrl = originalUrl,
                                finalUrl = currentUrl,
                                redirectCount = redirectCount,
                                success = false,
                                errorMessage = "Too many redirects."
                            )
                        }

                        // Resolve relative redirect destinations.
                        val nextUrl = URI(currentUrl)
                            .resolve(location)
                            .toString()

                        // Validate the new destination.
                        validateWebUrl(nextUrl)

                        currentUrl = nextUrl
                        redirectCount++

                    } else {

                        // We reached a non-redirect response.
                        // The final URL can still be analyzed even
                        // when the website returns an HTTP error.

                        return@withContext ResolvedUrl(
                            originalUrl = originalUrl,
                            finalUrl = currentUrl,
                            redirectCount = redirectCount,
                            success = true,
                            errorMessage = if (responseCode >= 400) {
                                "Destination returned HTTP error $responseCode."
                            } else {
                                null
                            }
                        )
                    }

                } finally {
                    connection.disconnect()
                }
            }

        } catch (e: Exception) {

            ResolvedUrl(
                originalUrl = originalUrl,
                finalUrl = currentUrl,
                redirectCount = redirectCount,
                success = false,
                errorMessage = e.message ?: "Unable to resolve URL."
            )
        } as ResolvedUrl
    }

    // Only allow valid HTTP and HTTPS destinations.
    private fun validateWebUrl(url: String) {

        val uri = URI(url)

        val scheme = uri.scheme?.lowercase(Locale.ROOT)

        require(scheme == "http" || scheme == "https") {
            "Only HTTP and HTTPS destinations are allowed."
        }

        require(!uri.host.isNullOrBlank()) {
            "The URL does not contain a valid hostname."
        }

        require(uri.userInfo == null) {
            "URLs containing embedded user information are not allowed."
        }
    }
}
