/// Settings of prioritized replay, which trains more often on the transitions that surprised the
/// agent most.
///
/// See [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952). Creating or loading an
/// agent throws ``GymnazoError/invalidConfiguration(_:)`` when a setting is out of range.
public struct PrioritizedReplay: Sendable, Codable, Equatable {
    /// How strongly errors decide what is sampled. With `0`, every transition is equally likely.
    public let alpha: Double
    /// How much the loss makes up for the uneven sampling at the start of training, from `0` for
    /// nothing to `1` for all of it. It rises to `1` by the end of training.
    public let beta: Double
    /// A small amount added to each error, so that transitions without one can still be sampled.
    public let epsilon: Double

    /// Creates the settings. Each parameter sets the property of the same name.
    public init(alpha: Double = 0.6, beta: Double = 0.4, epsilon: Double = 1e-6) {
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
    }

    func validate() throws {
        try requireSetting(
            (0...1).contains(alpha), "alpha must be between 0 and 1, got \(alpha).")
        try requireSetting((0...1).contains(beta), "beta must be between 0 and 1, got \(beta).")
        try requireSetting(
            epsilon > 0 && epsilon.isFinite, "epsilon must be positive, got \(epsilon).")
    }

    /// The value of ``beta`` at some point in training.
    func beta(progressRemaining: Double) -> Double {
        1 - (1 - beta) * min(max(progressRemaining, 0), 1)
    }
}
