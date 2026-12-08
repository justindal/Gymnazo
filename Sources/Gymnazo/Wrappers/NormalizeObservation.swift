import Foundation
import MLX

/// Normalizes observations to approximately mean 0 and variance 1.
///
/// Uses Welford's online algorithm to maintain running statistics.
public struct NormalizeObservation: Wrapper {
    public var env: any Env
    /// Added to the variance to avoid division by zero.
    public let epsilon: Float

    private let rms: RunningMeanStdMLX

    /// Creates the wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must have a shape.
    ///   - epsilon: Stability constant added to the standard deviation. Must be positive.
    /// - Throws: ``GymnazoError/invalidObservationSpace`` if the space has no shape, or
    ///   ``GymnazoError/invalidConfiguration(_:)`` if `epsilon` is not positive.
    public init(env: any Env, epsilon: Float = 1e-8) throws {
        guard epsilon > 0 else {
            throw GymnazoError.invalidConfiguration(
                "NormalizeObservation: epsilon must be positive, got \(epsilon)."
            )
        }
        self.env = env
        self.epsilon = epsilon
        guard let shape = env.observationSpace.shape else {
            throw GymnazoError.invalidObservationSpace
        }
        self.rms = RunningMeanStdMLX(shape: shape)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)
        rms.update(result.obs)
        let normalized_obs = (result.obs - rms.mean) / (rms.std + epsilon)

        return Step(
            obs: normalized_obs,
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        rms.update(result.obs)
        let normalized_obs = (result.obs - rms.mean) / (rms.std + epsilon)

        return Reset(obs: normalized_obs, info: result.info)
    }
}
