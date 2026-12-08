import MLX
import MLXNN

/// A network that turns observations into a feature vector for a policy or critic.
public protocol FeaturesExtractor: Module {
    /// The number of features extracted.
    var featuresDim: Int { get }
}

/// Protocol for a Features Extractor that operates on Dict observation spaces.
public protocol DictFeaturesExtractor: FeaturesExtractor {
    /// Extracts features from a dictionary of observations.
    func callAsFunction(_ observations: [String: MLXArray]) -> MLXArray
}
