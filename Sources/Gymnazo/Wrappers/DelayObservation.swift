//
//  DelayObservation.swift
//

import MLX

/// Delays observations by a fixed number of steps.
///
/// Mirrors Gymnasium's `DelayObservation`. Until `delay` observations have been produced
/// since the last reset, the wrapper returns zeros with the observation's shape and dtype.
///
/// ```swift
/// var env = try CartPole().observationsDelayed(by: 2)
/// ```
public struct DelayObservation: Wrapper {
    public var env: any Env

    /// Number of steps each observation is held back.
    public let delay: Int

    private var queue: [MLXArray] = []

    /// Creates an observation-delay wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - delay: Number of steps to delay observations. Must be non-negative.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if `delay` is negative.
    public init(env: any Env, delay: Int) throws {
        guard delay >= 0 else {
            throw GymnazoError.invalidConfiguration(
                "Observation delay must be non-negative, got \(delay)."
            )
        }
        self.env = env
        self.delay = delay
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        queue.removeAll(keepingCapacity: true)
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: delayed(result.obs), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        var result = try env.step(action)
        result.obs = delayed(result.obs)
        return result
    }

    public mutating func close() {
        queue.removeAll(keepingCapacity: false)
        env.close()
    }

    private mutating func delayed(_ observation: MLXArray) -> MLXArray {
        queue.append(observation)
        if queue.count > delay {
            return queue.removeFirst()
        }
        return MLXArray.zeros(observation.shape, dtype: observation.dtype)
    }
}
