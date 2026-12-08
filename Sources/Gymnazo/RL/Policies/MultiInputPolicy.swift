import MLX
import MLXNN

/// Multi-input policy protocol for actor-critic algorithms.
///
/// Used by A2C, PPO and similar algorithms for Dict observation spaces
/// that may contain multiple input types (images, vectors, etc.).
/// Uses ``CombinedExtractor`` as the default feature extractor, so the observation space must
/// be a ``Dict``.
public protocol MultiInputPolicy: ActorCriticPolicy {}

extension MultiInputPolicy {
    /// Creates a CombinedExtractor feature extractor for Dict observations.
    ///
    /// - Returns: A CombinedExtractor configured for the observation space.
    public func makeFeatureExtractor() -> any FeaturesExtractor {
        guard let dict = observationSpace as? Dict else {
            preconditionFailure("MultiInputPolicy requires a Dict observation space")
        }
        return CombinedExtractor(
            observationSpace: dict,
            featuresDim: 256,
            normalizedImage: true
        )
    }
}
