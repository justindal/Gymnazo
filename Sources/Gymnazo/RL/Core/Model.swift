import Foundation
import MLX
import MLXNN

/// A network that makes predictions from observations.
///
/// For policies, the prediction is an action.
/// For critics, the prediction is the estimated value of the observation.
public protocol Model: Module {
    /// The observation space of the environment.
    var observationSpace: any Space { get }
    /// The action space of the environment.
    var actionSpace: any Space { get }
    /// The network that extracts features, if any.
    var featuresExtractor: (any FeaturesExtractor)? { get }
    /// Whether image observations are divided by 255. Defaults to `true`.
    var normalizeImages: Bool { get }

    /// Creates a new features extractor instance.
    ///
    /// - Returns: A features extractor configured for the observation space.
    func makeFeatureExtractor() -> any FeaturesExtractor

    /// Preprocesses the observation if needed and extracts features.
    ///
    /// - Parameters:
    ///   - obs: The observation to process.
    ///   - featuresExtractor: The features extractor to use.
    /// - Returns: The extracted features as an MLXArray.
    func extractFeatures(obs: MLXArray, featuresExtractor: any FeaturesExtractor) -> MLXArray
}

extension Model {
    /// Whether image observations are divided by 255.
    public var normalizeImages: Bool { true }

    /// The network that extracts features from observations.
    public var featuresExtractor: (any FeaturesExtractor)? { nil }

    /// Preprocesses the observation and extracts features using the provided extractor.
    ///
    /// An extractor from ``FeaturesExtractorRegistry`` always gets a batch in the data type of the
    /// observation space. The result has no batch dimension when `obs` has none.
    ///
    /// - Parameters:
    ///   - obs: The observation to process.
    ///   - featuresExtractor: The features extractor to use.
    /// - Returns: The extracted features.
    public func extractFeatures(obs: MLXArray, featuresExtractor: any FeaturesExtractor) -> MLXArray
    {
        var preprocessed = obs

        if normalizeImages && obs.dtype == .uint8 {
            preprocessed = obs.asType(.float32) / 255.0
        }

        guard isCustomFeaturesExtractor(featuresExtractor) else {
            return featuresExtractor(preprocessed)
        }

        let shape = observationSpace.shape ?? []
        if let dtype = observationSpace.dtype, dtype != .uint8, preprocessed.dtype != dtype {
            preprocessed = preprocessed.asType(dtype)
        }
        let isSingle =
            preprocessed.ndim <= shape.count && preprocessed.size == shape.reduce(1, *)
        if isSingle || Array(preprocessed.shape.dropFirst()) != shape {
            preprocessed = preprocessed.reshaped([-1] + shape)
        }
        let features = featuresExtractor(preprocessed)
        return isSingle ? features.squeezed(axis: 0) : features
    }

    /// Extracts features from a Dict observation.
    ///
    /// - Parameters:
    ///   - obs: The Dict observation to process.
    ///   - featuresExtractor: The DictFeaturesExtractor to use.
    /// - Returns: The extracted features.
    public func extractFeatures(
        obs: [String: MLXArray],
        featuresExtractor: any DictFeaturesExtractor
    ) -> MLXArray {
        var pre: [String: MLXArray] = [:]
        for (key, arr) in obs {
            if normalizeImages && arr.dtype == .uint8 {
                pre[key] = arr.asType(.float32) / 255.0
            } else {
                pre[key] = arr
            }
        }
        return featuresExtractor(pre)
    }

    /// Sets the model to training or evaluation mode.
    ///
    /// - Parameter mode: If `true`, set to training mode; otherwise, evaluation mode.
    public func setTrainingMode(_ mode: Bool) {
        self.train(mode)
    }

    /// Sets the training mode unless the model is in it already.
    ///
    /// Agents need this at every step, and ``setTrainingMode(_:)`` visits every module.
    func ensureTrainingMode(_ mode: Bool) {
        if training != mode { setTrainingMode(mode) }
    }

    /// Saves the model parameters to a file.
    ///
    /// - Parameter url: The file URL to save to.
    /// - Throws: An error if saving fails.
    public func save(to url: URL) throws {
        let flattened = self.parameters().flattened()
        let weights = Dictionary(uniqueKeysWithValues: flattened)
        try MLX.save(arrays: weights, url: url)
    }

    /// Loads model parameters from a file.
    ///
    /// - Parameter url: The file URL to load from.
    /// - Throws: An error if loading fails.
    public func load(from url: URL) throws {
        let loaded = try MLX.loadArrays(url: url)
        try self.update(parameters: ModuleParameters.unflattened(loaded), verify: .noUnusedKeys)
    }
}
