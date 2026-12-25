import MLX
import MLXNN

/// A network that turns observations into a feature vector for a policy or critic.
///
/// Write your own as an MLX `Module`, and register it with ``FeaturesExtractorRegistry`` to use it
/// in an agent. `callAsFunction(_:)` takes a batch of observations with shape
/// `[batch] + observationSpace.shape` and returns features with shape `[batch, featuresDim]`.
public protocol FeaturesExtractor: UnaryLayer {
    /// The number of features extracted.
    var featuresDim: Int { get }
}

/// Protocol for a Features Extractor that operates on Dict observation spaces.
public protocol DictFeaturesExtractor: FeaturesExtractor {
    /// Extracts features from a dictionary of observations.
    func callAsFunction(_ observations: [String: MLXArray]) -> MLXArray
}

extension DictFeaturesExtractor {
    /// Stops the process, because this extractor needs one array for each key.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        preconditionFailure("\(type(of: self)) takes a dictionary of observations, not one array.")
    }
}

/// A features extractor that comes with Gymnazo.
///
/// These accept a single observation as well as a batch, and convert its data type themselves.
protocol BuiltInFeaturesExtractor: FeaturesExtractor {}

extension FlattenExtractor: BuiltInFeaturesExtractor {}
extension OneHotExtractor: BuiltInFeaturesExtractor {}
extension NatureCNN: BuiltInFeaturesExtractor {}
extension CombinedExtractor: BuiltInFeaturesExtractor {}

/// Whether `module` is a features extractor that someone else wrote.
func isCustomFeaturesExtractor(_ module: Module) -> Bool {
    module is any FeaturesExtractor && !(module is any BuiltInFeaturesExtractor)
}
