import MLX
import MLXNN

/// CNN policy protocol for actor-critic algorithms.
///
/// Used by A2C, PPO and similar algorithms for image observations.
/// Uses ``NatureCNN`` as the default feature extractor, so the observation space must be a
/// ``Box`` of shape `[H, W, C]`.
public protocol CNNPolicy: ActorCriticPolicy {}

extension CNNPolicy {
    /// Creates a NatureCNN feature extractor for image observations.
    ///
    /// - Returns: A NatureCNN configured for the observation space.
    public func makeFeatureExtractor() -> any FeaturesExtractor {
        guard let box = boxSpace(from: observationSpace) else {
            preconditionFailure(
                "CNNPolicy requires a Box observation space, got \(type(of: observationSpace))"
            )
        }
        return NatureCNN(observationSpace: box, normalizedImage: true)
    }
}
