//
//  MaxAndSkipObservation.swift
//

import MLX

/// Repeats each action for `skip` steps and returns the element-wise max of the last two observations.
///
/// Mirrors Gymnasium's `MaxAndSkipObservation`, the frame-skipping wrapper from
/// Stable-Baselines3's Atari preprocessing. Rewards are summed over the skipped steps, and
/// the loop stops early when the episode terminates or is truncated. ``FrameSkip`` and
/// ``RepeatAction`` skip without max-pooling.
///
/// ```swift
/// var env = try CarRacing().maxAndSkip(4)
/// ```
public struct MaxAndSkipObservation: Wrapper {
    public var env: any Env

    /// Number of inner steps taken for each call to `step(_:)`.
    public let skip: Int

    /// Creates a max-and-skip wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must have a shape.
    ///   - skip: Number of steps to repeat each action. Must be at least 2.
    /// - Throws: ``GymnazoError/invalidFrameSkip(_:)`` if `skip` is less than 2, or
    ///   ``GymnazoError/invalidObservationSpace`` if the observation space has no shape.
    public init(env: any Env, skip: Int = 4) throws {
        guard skip >= 2 else {
            throw GymnazoError.invalidFrameSkip(skip)
        }
        guard env.observationSpace.shape != nil else {
            throw GymnazoError.invalidObservationSpace
        }
        self.env = env
        self.skip = skip
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        var totalReward = 0.0
        var previous: MLXArray?
        var last = try env.step(action)
        totalReward += last.reward
        var taken = 1
        while taken < skip, !last.terminated, !last.truncated {
            previous = last.obs
            last = try env.step(action)
            totalReward += last.reward
            taken += 1
        }
        if let previous {
            last.obs = MLX.maximum(previous, last.obs)
        }
        last.reward = totalReward
        return last
    }
}
