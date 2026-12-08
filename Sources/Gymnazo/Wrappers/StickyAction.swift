//
//  StickyAction.swift
//

import MLX

/// Repeats the previous action with a fixed probability.
///
/// Mirrors Gymnasium's `StickyAction` (Machado et al., 2018). Once a repeat is triggered, the
/// previous action is reused for a number of steps drawn from `repeatActionDuration`.
///
/// The repeat decisions come from a ``SeededGenerator`` that is reseeded whenever
/// `reset(seed:options:)` receives a seed, so seeded runs are reproducible.
///
/// ```swift
/// var env = try await Gymnazo.make("CartPole")
///     .stickyActions(probability: 0.25)
/// ```
public struct StickyAction: Wrapper {
    public var env: any Env

    /// Probability, in `[0, 1)`, that a new run of repeated actions starts on a step.
    public let repeatActionProbability: Float

    /// Inclusive range the length of each repeat run is drawn from.
    public let repeatActionDuration: ClosedRange<Int>

    private var generator: SeededGenerator
    private var lastAction: MLXArray?
    private var isSticky = false
    private var numRepeats = 0
    private var repeatsTaken = 0

    /// Creates a sticky-action wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - repeatActionProbability: Probability of repeating the previous action, in `[0, 1)`.
    ///   - repeatActionDuration: Inclusive range of steps each repeat lasts. Bounds must be at least 1.
    ///   - seed: Seed for the repeat decisions until a seeded reset.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` for an invalid probability or duration.
    public init(
        env: any Env,
        repeatActionProbability: Float,
        repeatActionDuration: ClosedRange<Int> = 1...1,
        seed: UInt64 = 0
    ) throws {
        guard repeatActionProbability >= 0, repeatActionProbability < 1 else {
            throw GymnazoError.invalidConfiguration(
                "repeatActionProbability must be in [0, 1), got \(repeatActionProbability)."
            )
        }
        guard repeatActionDuration.lowerBound >= 1 else {
            throw GymnazoError.invalidConfiguration(
                "repeatActionDuration must be at least 1, got \(repeatActionDuration)."
            )
        }
        self.env = env
        self.repeatActionProbability = repeatActionProbability
        self.repeatActionDuration = repeatActionDuration
        self.generator = SeededGenerator(seed: seed)
    }

    /// Creates a sticky-action wrapper that repeats for a fixed number of steps.
    public init(
        env: any Env,
        repeatActionProbability: Float,
        repeatActionDuration: Int,
        seed: UInt64 = 0
    ) throws {
        guard repeatActionDuration >= 1 else {
            throw GymnazoError.invalidConfiguration(
                "repeatActionDuration must be at least 1, got \(repeatActionDuration)."
            )
        }
        try self.init(
            env: env,
            repeatActionProbability: repeatActionProbability,
            repeatActionDuration: repeatActionDuration...repeatActionDuration,
            seed: seed
        )
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        if let seed {
            generator = SeededGenerator(seed: seed)
        }
        lastAction = nil
        isSticky = false
        numRepeats = 0
        repeatsTaken = 0
        return try env.reset(seed: seed, options: options)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        try env.step(self.action(action))
    }

    /// Returns the action that is passed to the inner environment and updates the repeat state.
    public mutating func action(_ action: MLXArray) -> MLXArray {
        var applied = action
        if let lastAction,
            isSticky || generator.uniform(in: 0...1) < repeatActionProbability
        {
            if numRepeats == 0 {
                numRepeats = Int.random(in: repeatActionDuration, using: &generator)
            }
            applied = lastAction
            isSticky = true
            repeatsTaken += 1
        }
        if isSticky && numRepeats == repeatsTaken {
            isSticky = false
            numRepeats = 0
            repeatsTaken = 0
        }
        lastAction = applied
        return applied
    }
}
