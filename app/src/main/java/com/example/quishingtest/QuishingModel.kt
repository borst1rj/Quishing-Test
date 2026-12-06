package com.example.quishingtest

import android.content.Context
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

class QuishingModel(context: Context) : Closeable {

    companion object {
        private const val MODEL_FILE = "quishing_model.tflite"
        private const val SCALER_FILE = "scaler.json"
        private const val FEATURE_COUNT = 18
    }

    data class PredictionResult(
        val originalUrl: String,
        val normalizedUrl: String,
        val rawFeatures: FloatArray,
        val scaledFeatures: FloatArray,
        val phishingProbability: Float,
        val trustScore: Int,
        val riskLevel: String
    )

    private val interpreter: Interpreter

    private val scalerMean: FloatArray
    private val scalerScale: FloatArray

    init {

        // Load public suffix rules before extracting URLs.
        UrlFeatureExtractor.initialize(context)

        // ---------------------------------------------
        // Load the TensorFlow Lite model from assets.
        // ---------------------------------------------

        val modelBytes = context.assets
            .open(MODEL_FILE)
            .use { it.readBytes() }

        val modelBuffer = ByteBuffer
            .allocateDirect(modelBytes.size)
            .order(ByteOrder.nativeOrder())

        modelBuffer.put(modelBytes)
        modelBuffer.rewind()

        interpreter = Interpreter(
            modelBuffer,
            Interpreter.Options().setNumThreads(4)
        )

        // ---------------------------------------------
        // Verify model input and output dimensions.
        // ---------------------------------------------

        val inputShape = interpreter
            .getInputTensor(0)
            .shape()

        val outputShape = interpreter
            .getOutputTensor(0)
            .shape()

        require(
            inputShape.contentEquals(intArrayOf(1, FEATURE_COUNT))
        ) {
            "Unexpected model input shape: ${inputShape.contentToString()}"
        }

        require(
            outputShape.contentEquals(intArrayOf(1, 1))
        ) {
            "Unexpected model output shape: ${outputShape.contentToString()}"
        }


        // ---------------------------------------------
        // Load and verify scaler JSON.
        // ---------------------------------------------

        val scalerText = context.assets
            .open(SCALER_FILE)
            .bufferedReader()
            .use { it.readText() }

        val scalerJson = JSONObject(scalerText)

        // Verify feature order.

        val jsonFeatures = scalerJson.getJSONArray("feature_names")

        require(jsonFeatures.length() == FEATURE_COUNT) {
            "Scaler must contain exactly 18 feature names"
        }

        val expectedFeatures = UrlFeatureExtractor.featureNames

        for (index in 0 until FEATURE_COUNT) {
            val jsonName = jsonFeatures.getString(index)
            val kotlinName = expectedFeatures[index]

            require(jsonName == kotlinName) {
                "Feature mismatch at position $index: " +
                        "JSON=$jsonName, Kotlin=$kotlinName"
            }
        }

        // Load scaler values.

        scalerMean = readScalerArray(scalerJson, "mean")
        scalerScale = readScalerArray(scalerJson, "scale")

        require(scalerMean.size == FEATURE_COUNT) {
            "Scaler mean must contain 18 values"
        }

        require(scalerScale.size == FEATURE_COUNT) {
            "Scaler scale must contain 18 values"
        }

        require(scalerMean.all { it.isFinite() }) {
            "Scaler mean contains invalid values"
        }

        require(scalerScale.all { it > 0f && it.isFinite() }) {
            "Scaler contains invalid scale values"
        }

        println("Scaler loaded successfully.")
        println("All 18 feature names match.")

    }

    private fun readScalerArray(
        json: JSONObject,
        key: String
    ): FloatArray {

        val array = json.getJSONArray(key)

        return FloatArray(array.length()) { index ->
            array.getDouble(index).toFloat()
        }
    }

    // ---------------------------------------------
    // Apply the same StandardScaler used in Python.
    // ---------------------------------------------

    private fun scaleFeatures(rawFeatures: FloatArray): FloatArray {

        require(rawFeatures.size == FEATURE_COUNT) {
            "Expected 18 raw features"
        }

        return FloatArray(FEATURE_COUNT) { index ->

            (rawFeatures[index] - scalerMean[index]) /
                    scalerScale[index]
        }
    }

    // ---------------------------------------------
    // Predict a URL.
    // ---------------------------------------------

    @Synchronized
    fun predict(url: String): PredictionResult {

        // Extract the 18 features.
        val extracted = UrlFeatureExtractor.extract(url)

        val rawFeatures = extracted.values

        // Standardize using the training scaler.
        val scaledFeatures = scaleFeatures(rawFeatures)

        // Create TensorFlow Lite input.
        val input = arrayOf(scaledFeatures)

        // Model output: sigmoid probability of phishing.
        val output = Array(1) {
            FloatArray(1)
        }

        interpreter.run(input, output)

        val phishingProbability = output[0][0]

        require(
            phishingProbability.isFinite() &&
                    phishingProbability in 0f..1f
        ) {
            "Model returned an invalid phishing probability"
        }

        // Convert phishing probability into trust score.
        val trustScore = (
                (1f - phishingProbability) * 100f
                ).toInt().coerceIn(0, 100)

        // Simple risk categories. These thresholds are
        // application choices, not trained model classes.
        val riskLevel = when {
            phishingProbability >= 0.70f -> "High Risk"
            phishingProbability >= 0.30f -> "Medium Risk"
            else -> "Low Risk"
        }

        android.util.Log.d(
            "QuishingML",
            "Raw feature vector: ${rawFeatures.contentToString()}"
        )

        android.util.Log.d(
            "QuishingML",
            "Scaled feature vector: ${scaledFeatures.contentToString()}"
        )

        android.util.Log.d(
            "QuishingML",
            "Feature mapping: ${
                UrlFeatureExtractor.featureNames.zip(rawFeatures.toList())
            }"
        )

        return PredictionResult(
            originalUrl = url,
            normalizedUrl = extracted.normalizedUrl,
            rawFeatures = rawFeatures.copyOf(),
            scaledFeatures = scaledFeatures,
            phishingProbability = phishingProbability,
            trustScore = trustScore,
            riskLevel = riskLevel
        )


    }

    // ---------------------------------------------
    // Release TensorFlow Lite resources.
    // ---------------------------------------------

    override fun close() {
        interpreter.close()
    }
}
