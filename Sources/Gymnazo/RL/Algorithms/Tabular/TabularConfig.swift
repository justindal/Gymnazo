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
    /// Whether the agent only chooses actions that the environment's ``EnvInfoKey/actionMask`` allows.
    ///
    /// This has no effect in an environment that reports no mask.
    public let usesActionMasks: Bool

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        learningRate: Double = 0.1,
        gamma: Double = 0.99,
        epsilon: Double = 1.0,
        epsilonDecay: Double = 0.999,
        minEpsilon: Double = 0.05,
        usesActionMasks: Bool = true
    ) {
        self.learningRate = learningRate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilonDecay = epsilonDecay
        self.minEpsilon = minEpsilon
        self.usesActionMasks = usesActionMasks
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            learningRate: try values.decode(Double.self, forKey: .learningRate),
            gamma: try values.decode(Double.self, forKey: .gamma),
            epsilon: try values.decode(Double.self, forKey: .epsilon),
            epsilonDecay: try values.decode(Double.self, forKey: .epsilonDecay),
            minEpsilon: try values.decode(Double.self, forKey: .minEpsilon),
            // Checkpoints from v0.18 and earlier don't have this setting.
            usesActionMasks: try values.decodeIfPresent(Bool.self, forKey: .usesActionMasks)
                ?? true)
    }
}
