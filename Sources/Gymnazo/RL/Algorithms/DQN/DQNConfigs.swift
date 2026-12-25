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

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        netArch: [Int] = [64, 64],
        featuresExtractor: FeaturesExtractorConfig = .auto,
        activation: ActivationConfig = .relu,
        normalizeImages: Bool = true
    ) {
        self.netArch = netArch
        self.featuresExtractor = featuresExtractor
        self.activation = activation
        self.normalizeImages = normalizeImages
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
        replayFrameStack: ReplayBuffer.Configuration.FrameStackConfig? = nil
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
