//
//  RepeatAction.swift
//

import MLX

/// Repeats each action for a fixed number of steps and sums the rewards.
///
/// Mirrors Gymnasium's `RepeatAction` (added in 1.3). Unlike ``StickyAction``, which randomly
/// replaces the agent's action with the previous one, this wrapper always executes the
/// current action `numRepeats` times. The loop stops early when the episode terminates
/// or is truncated, and the last observation and info are returned.
///
/// ```swift
/// var env = try CartPole().actionsRepeated(4)
/// ```
public struct RepeatAction: Wrapper {
    public var env: any Env

    /// Number of inner steps taken for each call to `step(_:)`.
    public let numRepeats: Int

    /// Creates a repeat-action wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - numRepeats: Number of times each action is repeated. Must be at least 1.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if `numRepeats` is less than 1.
    public init(env: any Env, numRepeats: Int) throws {
        guard numRepeats >= 1 else {
            throw GymnazoError.invalidConfiguration(
                "numRepeats must be at least 1, got \(numRepeats)."
            )
        }
        self.env = env
        self.numRepeats = numRepeats
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        var totalReward = 0.0
        var last = try env.step(action)
        totalReward += last.reward
        var taken = 1
        while taken < numRepeats, !last.terminated, !last.truncated {
            last = try env.step(action)
            totalReward += last.reward
            taken += 1
        }
        last.reward = totalReward
        return last
    }
}
