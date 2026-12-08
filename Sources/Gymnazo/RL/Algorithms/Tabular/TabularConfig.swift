/// Learning and exploration settings for ``TabularAgent``.
public struct TabularConfig: Sendable, Codable {
    /// The step size of each update.
    public let learningRate: Double
    /// The discount factor.
    public let gamma: Double
    /// The initial exploration rate.
    public let epsilon: Double
    /// The factor applied to the exploration rate after each episode.
    public let epsilonDecay: Double
    /// The lowest exploration rate.
    public let minEpsilon: Double

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        learningRate: Double = 0.1,
        gamma: Double = 0.99,
        epsilon: Double = 1.0,
        epsilonDecay: Double = 0.999,
        minEpsilon: Double = 0.05
    ) {
        self.learningRate = learningRate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilonDecay = epsilonDecay
        self.minEpsilon = minEpsilon
    }
}
