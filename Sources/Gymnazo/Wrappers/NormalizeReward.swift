import Foundation
import MLX

/// Normalizes immediate rewards using a running estimate of return variance.
public struct NormalizeReward: Wrapper {
    public var env: any Env
    /// The discount factor of the tracked return.
    public let gamma: Double
    /// Added to the variance to avoid division by zero.
    public let epsilon: Double

    /// Whether new returns update the running statistics. Set to `false` for evaluation.
    public var updateRunningMean = true

    private let rms = RunningMeanStd<Double>()
    private var returns: Double = 0

    /// Creates the wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - gamma: Discount factor used to compute the running return.
    ///   - epsilon: Numerical stability constant.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if `gamma` is outside `[0, 1]` or
    ///   `epsilon` is not positive.
    public init(env: any Env, gamma: Double = 0.99, epsilon: Double = 1e-8) throws {
        guard (0...1).contains(gamma) else {
            throw GymnazoError.invalidConfiguration(
                "NormalizeReward: gamma must be in [0, 1], got \(gamma)."
            )
        }
        guard epsilon > 0 else {
            throw GymnazoError.invalidConfiguration(
                "NormalizeReward: epsilon must be positive, got \(epsilon)."
            )
        }
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
    }

    /// Wraps `env` with `gamma` 0.99 and `epsilon` 1e-8.
    public init(env: any Env) {
        self.env = env
        self.gamma = 0.99
        self.epsilon = 1e-8
    }

    /// A snapshot of the running statistics.
    public var statistics: NormalizationStatistics { rms.statistics }

    /// Replaces the running statistics.
    ///
    /// Copies of this wrapper share their statistics, so they change too.
    ///
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if the element count differs.
    public func setStatistics(_ statistics: NormalizationStatistics) throws {
        try rms.setStatistics(statistics)
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        returns = 0
        return try env.reset(seed: seed, options: options)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try env.step(action)

        returns = gamma * returns + result.reward
        if updateRunningMean { rms.update(returns) }

        let denom = Foundation.sqrt(rms.variance + epsilon)
        let normalized = result.reward / denom

        if result.terminated || result.truncated {
            returns = 0
        }

        return Step(
            obs: result.obs,
            reward: normalized,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info
        )
    }
}
