import MLX
import MLXNN
import MLXOptimizers

/// Configuration for the DQN Q-Network.
public struct DQNPolicyConfig: Sendable, Codable, Equatable {
    /// The hidden layer sizes of each network.
    public var netArch: [Int]
    /// How the features extractor is built.
    public var featuresExtractor: FeaturesExtractorConfig
    /// The activation placed after each hidden layer.
    public var activation: ActivationConfig
    /// Whether image observations are divided by 255.
    public var normalizeImages: Bool
    /// Whether the network estimates the value of a state and the advantage of each action apart.
    ///
    /// The two estimates share the hidden layers and add up to the Q-values, as in
    /// [dueling networks](https://arxiv.org/abs/1511.06581).
    public var dueling: Bool

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        netArch: [Int] = [64, 64],
        featuresExtractor: FeaturesExtractorConfig = .auto,
        activation: ActivationConfig = .relu,
        normalizeImages: Bool = true,
        dueling: Bool = false
    ) {
        self.netArch = netArch
        self.featuresExtractor = featuresExtractor
        self.activation = activation
        self.normalizeImages = normalizeImages
        self.dueling = dueling
    }

    /// Decodes a configuration. Settings that an older checkpoint lacks get their default.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            netArch: try container.decode([Int].self, forKey: .netArch),
            featuresExtractor: try container.decode(
                FeaturesExtractorConfig.self, forKey: .featuresExtractor),
            activation: try container.decode(ActivationConfig.self, forKey: .activation),
            normalizeImages: try container.decode(Bool.self, forKey: .normalizeImages),
            dueling: try container.decodeIfPresent(Bool.self, forKey: .dueling) ?? false
        )
    }
}

/// Configuration for DQN hyperparameters.
///
/// Creating or loading a ``DQN`` agent throws ``GymnazoError/invalidConfiguration(_:)`` when a
/// setting is out of range.
public struct DQNConfig: Sendable, Codable {
    public let bufferSize: Int
    /// Steps collected before training starts.
    public let learningStarts: Int
    /// The minibatch size of each gradient step.
    public let batchSize: Int
    /// The soft update coefficient for the target network. `1` copies it outright.
    public let tau: Double
    /// The discount factor.
    public let gamma: Double
    /// How often training rounds run.
    public let trainFrequency: TrainFrequency
    /// Gradient steps per training round.
    public let gradientSteps: GradientSteps
    /// The number of environment steps between target network updates.
    public let targetUpdateInterval: Int
    /// The fraction of training over which epsilon decays.
    public let explorationFraction: Double
    /// The initial epsilon.
    public let explorationInitialEps: Double
    /// The final epsilon.
    public let explorationFinalEps: Double
    /// The gradient norm clip, or `nil` for none.
    public let maxGradNorm: Double?
    /// Whether the replay buffer derives next observations from the following entry instead of storing them.
    ///
    /// Turn ``handleTimeoutTermination`` off to use this.
    public let optimizeMemoryUsage: Bool
    /// Whether truncated episodes bootstrap from the next observation instead of counting as terminal.
    public let handleTimeoutTermination: Bool
    /// Frame stacking applied inside the replay buffer, or `nil` for none.
    public let replayFrameStack: ReplayBuffer.Configuration.FrameStackConfig?
    /// Whether the Q-network picks the next action that the target network scores.
    ///
    /// The target network does both by default, which tends to overrate actions. See
    /// [Double DQN](https://arxiv.org/abs/1509.06461).
    public let doubleQ: Bool
    /// Whether the agent only chooses actions that the environment's ``EnvInfoKey/actionMask`` allows.
    ///
    /// The learning target then leaves out the other actions as well. This has no effect in an
    /// environment that reports no mask.
    public let usesActionMasks: Bool
    /// The number of steps of rewards that the learning target adds up before it estimates the rest.
    ///
    /// Larger values pass rewards back faster, but also learn from the random moves on the way. The
    /// target uses fewer steps when the episode ends first. See
    /// [Rainbow](https://arxiv.org/abs/1710.02298).
    public let nSteps: Int
    /// Settings for training more often on transitions with large errors, or `nil` to sample all of
    /// them equally.
    public let prioritizedReplay: PrioritizedReplay?

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        bufferSize: Int = 1_000_000,
        learningStarts: Int = 100,
        batchSize: Int = 32,
        tau: Double = 1.0,
        gamma: Double = 0.99,
        trainFrequency: TrainFrequency = TrainFrequency(frequency: 4, unit: .step),
        gradientSteps: GradientSteps = .fixed(1),
        targetUpdateInterval: Int = 10_000,
        explorationFraction: Double = 0.1,
        explorationInitialEps: Double = 1.0,
        explorationFinalEps: Double = 0.05,
        maxGradNorm: Double? = 10.0,
        optimizeMemoryUsage: Bool = false,
        handleTimeoutTermination: Bool = true,
        replayFrameStack: ReplayBuffer.Configuration.FrameStackConfig? = nil,
        doubleQ: Bool = false,
        usesActionMasks: Bool = true,
        nSteps: Int = 1,
        prioritizedReplay: PrioritizedReplay? = nil
    ) {
        self.bufferSize = bufferSize
        self.learningStarts = learningStarts
        self.batchSize = batchSize
        self.tau = tau
        self.gamma = gamma
        self.trainFrequency = trainFrequency
        self.gradientSteps = gradientSteps
        self.targetUpdateInterval = targetUpdateInterval
        self.explorationFraction = explorationFraction
        self.explorationInitialEps = explorationInitialEps
        self.explorationFinalEps = explorationFinalEps
        self.maxGradNorm = maxGradNorm
        self.optimizeMemoryUsage = optimizeMemoryUsage
        self.handleTimeoutTermination = handleTimeoutTermination
        self.replayFrameStack = replayFrameStack
        self.doubleQ = doubleQ
        self.usesActionMasks = usesActionMasks
        self.nSteps = nSteps
        self.prioritizedReplay = prioritizedReplay
    }

    /// Decodes a configuration. Settings that an older checkpoint lacks get their default.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            bufferSize: try container.decode(Int.self, forKey: .bufferSize),
            learningStarts: try container.decode(Int.self, forKey: .learningStarts),
            batchSize: try container.decode(Int.self, forKey: .batchSize),
            tau: try container.decode(Double.self, forKey: .tau),
            gamma: try container.decode(Double.self, forKey: .gamma),
            trainFrequency: try container.decode(TrainFrequency.self, forKey: .trainFrequency),
            gradientSteps: try container.decode(GradientSteps.self, forKey: .gradientSteps),
            targetUpdateInterval: try container.decode(Int.self, forKey: .targetUpdateInterval),
            explorationFraction: try container.decode(Double.self, forKey: .explorationFraction),
            explorationInitialEps: try container.decode(
                Double.self, forKey: .explorationInitialEps),
            explorationFinalEps: try container.decode(Double.self, forKey: .explorationFinalEps),
            maxGradNorm: try container.decodeIfPresent(Double.self, forKey: .maxGradNorm),
            optimizeMemoryUsage: try container.decode(Bool.self, forKey: .optimizeMemoryUsage),
            handleTimeoutTermination: try container.decode(
                Bool.self, forKey: .handleTimeoutTermination),
            replayFrameStack: try container.decodeIfPresent(
                ReplayBuffer.Configuration.FrameStackConfig.self, forKey: .replayFrameStack),
            doubleQ: try container.decodeIfPresent(Bool.self, forKey: .doubleQ) ?? false,
            usesActionMasks: try container.decodeIfPresent(Bool.self, forKey: .usesActionMasks)
                ?? true,
            nSteps: try container.decodeIfPresent(Int.self, forKey: .nSteps) ?? 1,
            prioritizedReplay: try container.decodeIfPresent(
                PrioritizedReplay.self, forKey: .prioritizedReplay)
        )
    }

    /// Throws when a setting would stop the process or keep the agent from training.
    func validate() throws {
        try requireSetting(bufferSize > 0, "bufferSize must be positive, got \(bufferSize).")
        try requireSetting(
            learningStarts >= 0, "learningStarts can't be negative, got \(learningStarts).")
        try requireSetting(batchSize > 0, "batchSize must be positive, got \(batchSize).")
        try requireSetting((0...1).contains(tau), "tau must be between 0 and 1, got \(tau).")
        try requireSetting(
            (0...1).contains(gamma), "gamma must be between 0 and 1, got \(gamma).")
        try requireSetting(nSteps > 0, "nSteps must be positive, got \(nSteps).")
        try prioritizedReplay?.validate()
        if case .fixed(let steps) = gradientSteps {
            try requireSetting(
                steps > 0,
                "gradientSteps must be positive, got \(steps). "
                    + "Use .asCollectedSteps to match the collected steps.")
        }
        try requireSetting(
            targetUpdateInterval > 0,
            "targetUpdateInterval must be positive, got \(targetUpdateInterval).")
        try requireSetting(
            (0...1).contains(explorationFraction),
            "explorationFraction must be between 0 and 1, got \(explorationFraction).")
        try requireSetting(
            (0...1).contains(explorationInitialEps),
            "explorationInitialEps must be between 0 and 1, got \(explorationInitialEps).")
        try requireSetting(
            explorationFinalEps >= 0 && explorationFinalEps <= explorationInitialEps,
            "explorationFinalEps must be between 0 and explorationInitialEps "
                + "(\(explorationInitialEps)), got \(explorationFinalEps).")
        if let maxGradNorm {
            try requireSetting(
                maxGradNorm > 0,
                "maxGradNorm must be positive, got \(maxGradNorm). Use nil to turn clipping off.")
        }
        if optimizeMemoryUsage {
            try requireSetting(
                !handleTimeoutTermination,
                "optimizeMemoryUsage can't be combined with handleTimeoutTermination. "
                    + "Turn one of them off.")
            try requireSetting(bufferSize > 1, "optimizeMemoryUsage needs a bufferSize above 1.")
        }
    }
}

/// Optimizer configuration for DQN.
public struct DQNOptimizerConfig: Sendable, Codable, Equatable {
    /// The Q-network optimizer settings.
    public var optimizer: OptimizerConfig

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(optimizer: OptimizerConfig = .adam()) {
        self.optimizer = optimizer
    }
}
