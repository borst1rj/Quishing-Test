
package com.example.quishingtest

import android.content.Context
import android.util.Log
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

data class MLResult(
    val phishingProbability: Float,
    val trustScore: Int
)

class MLUrlClassifier(context: Context) : AutoCloseable {

    private val interpreter: Interpreter
    private val means: FloatArray
    private val scales: FloatArray

    // Must match the exact feature order used to train the new 18-feature model.
    private val featureNames = listOf(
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

    init {
        // Load the updated TensorFlow Lite model from app/src/main/assets.
        val modelBuffer = loadModel(context, "quishing_model.tflite")
        interpreter = Interpreter(modelBuffer)

        // Load the scaler generated during training.
        val scalerText = context.assets.open("scaler.json")
            .bufferedReader()
            .use { it.readText() }

        val scalerJson = JSONObject(scalerText)

        // Confirm the scaler has the same feature names in the same order.
        val savedFeatures = scalerJson.getJSONArray("features")

        require(savedFeatures.length() == featureNames.size) {
            "Scaler must contain exactly ${featureNames.size} features, " +
                    "but contains ${savedFeatures.length()}."
        }

        for (i in featureNames.indices) {
            require(savedFeatures.getString(i) == featureNames[i]) {
                "Feature order mismatch at position $i: " +
                        "expected ${featureNames[i]}, " +
                        "found ${savedFeatures.getString(i)}."
            }
        }

        // Load the training means and scales.
        val meanJson = scalerJson.getJSONArray("mean")
        val scaleJson = scalerJson.getJSONArray("scale")

        require(
            meanJson.length() == featureNames.size &&
                    scaleJson.length() == featureNames.size
        ) {
            "Scaler must contain exactly 18 mean and 18 scale values."
        }

        means = FloatArray(featureNames.size) {
            meanJson.getDouble(it).toFloat()
        }

        scales = FloatArray(featureNames.size) {
            scaleJson.getDouble(it).toFloat()
        }

        require(means.all { it.isFinite() }) {
            "Scaler contains an invalid mean value."
        }

        require(scales.all { it.isFinite() && it > 0f }) {
            "Scaler contains an invalid scale value."
        }

        // Verify that the TFLite model expects 18 input features.
        val inputShape = interpreter.getInputTensor(0).shape()
        require(
            inputShape.size == 2 &&
                    inputShape[0] == 1 &&
                    inputShape[1] == featureNames.size
        ) {
            "Model input shape must be [1, 18], but was " +
                    inputShape.contentToString() + "."
        }

        // Verify that the model returns one prediction value.
        val outputShape = interpreter.getOutputTensor(0).shape()
        require(
            outputShape.size == 2 &&
                    outputShape[0] == 1 &&
                    outputShape[1] == 1
        ) {
            "Model output shape must be [1, 1], but was " +
                    outputShape.contentToString() + "."
        }
    }

    fun predict(rawFeatures: FloatArray): MLResult {
        require(rawFeatures.size == featureNames.size) {
            "Expected 18 features but received ${rawFeatures.size}."
        }

        require(rawFeatures.all { it.isFinite() }) {
            "Input features contain invalid numeric values."
        }

        // Apply the same standardization used during model training:
        // scaled_value = (raw_value - training_mean) / training_scale
        val scaledFeatures = FloatArray(rawFeatures.size) { i ->
            (rawFeatures[i] - means[i]) / scales[i]
        }

        val input = ByteBuffer
            .allocateDirect(scaledFeatures.size * 4)
            .order(ByteOrder.nativeOrder())

        scaledFeatures.forEach { input.putFloat(it) }
        input.rewind()

        val output = Array(1) { FloatArray(1) }
        Log.d("QuishingML", "Raw features: ${rawFeatures.contentToString()}")
        Log.d("QuishingML", "Scaled features: ${scaledFeatures.contentToString()}")
        interpreter.run(input, output)

        // Add these logs AFTER the model runs
        Log.d("QuishingML", "Model output: ${output[0][0]}")

        val phishingProbability = output[0][0].coerceIn(0f, 1f)

        val trustScore = ((1f - phishingProbability) * 100f)
            .toInt()
            .coerceIn(0, 100)

        Log.d("QuishingML", "Phishing probability: $phishingProbability")
        Log.d("QuishingML", "Trust score: $trustScore")

        return MLResult(
            phishingProbability = phishingProbability,
            trustScore = trustScore
        )
    }

    private fun loadModel(
        context: Context,
        modelName: String
    ): ByteBuffer {
        context.assets.openFd(modelName).use { asset ->
            FileInputStream(asset.fileDescriptor).channel.use { channel ->
                return channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    asset.startOffset,
                    asset.declaredLength
                )
            }
        }
    }

    override fun close() {
        interpreter.close()
    }
}
