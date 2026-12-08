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
        let safeTrainFrequency = TrainFrequency(
            frequency: max(1, trainFrequency.frequency),
            unit: trainFrequency.unit
        )
        let safeGradientSteps: GradientSteps
        switch gradientSteps {
        case .fixed(let steps):
            safeGradientSteps = .fixed(max(1, steps))
        case .asCollectedSteps:
            safeGradientSteps = .asCollectedSteps
        }
        let safeInitialEps = min(max(explorationInitialEps, 0.0), 1.0)
        let safeFinalEps = min(
            max(explorationFinalEps, 0.0),
            safeInitialEps
        )
        let safeOptimizeMemoryUsage =
            optimizeMemoryUsage && handleTimeoutTermination
            ? false : optimizeMemoryUsage

        self.bufferSize = max(1, bufferSize)
        self.learningStarts = max(0, learningStarts)
        self.batchSize = max(1, batchSize)
        self.tau = min(max(tau, 0.0), 1.0)
        self.gamma = min(max(gamma, 0.0), 1.0)
        self.trainFrequency = safeTrainFrequency
        self.gradientSteps = safeGradientSteps
        self.targetUpdateInterval = max(1, targetUpdateInterval)
        self.explorationFraction = min(max(explorationFraction, 1e-9), 1.0)
        self.explorationInitialEps = safeInitialEps
        self.explorationFinalEps = safeFinalEps
        self.maxGradNorm = maxGradNorm.map { max(0.0, $0) }
        self.optimizeMemoryUsage = safeOptimizeMemoryUsage
        self.handleTimeoutTermination = handleTimeoutTermination
        self.replayFrameStack = replayFrameStack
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
