/// The unit of ``TrainFrequency``.
public enum TrainFrequencyUnit: String, Sendable, Codable {
    case step
    case episode
}

/// How often an off-policy algorithm trains.
public struct TrainFrequency: Sendable, Codable {
    /// The number of units between training rounds.
    public let frequency: Int
    /// Whether ``frequency`` counts steps or episodes.
    public let unit: TrainFrequencyUnit

    /// Creates a train frequency. Values below 1 become 1.
    public init(frequency: Int, unit: TrainFrequencyUnit = .step) {
        self.frequency = max(1, frequency)
        self.unit = unit
    }
}

/// How many gradient steps each training round takes.
public enum GradientSteps: Sendable, Codable {
    case fixed(Int)
    case asCollectedSteps
}

/// Replay and update settings shared by ``SAC`` and ``TD3``.
public struct OffPolicyConfig: Sendable, Codable {
    public let bufferSize: Int
    /// Steps collected before training starts.
    public let learningStarts: Int
    /// The minibatch size of each gradient step.
    public let batchSize: Int
    /// The soft update coefficient for target networks, between 0 and 1.
    public let tau: Double
    /// The discount factor.
    public let gamma: Double
    /// How often training rounds run.
    public let trainFrequency: TrainFrequency
    /// Gradient steps per training round.
    public let gradientSteps: GradientSteps
    /// Gradient steps between target network updates.
    public let targetUpdateInterval: Int
    /// Whether the replay buffer derives next observations from the following entry instead of storing them.
    public let optimizeMemoryUsage: Bool
    /// Whether truncated episodes bootstrap from the next observation instead of counting as terminal.
    public let handleTimeoutTermination: Bool
    /// Frame stacking applied inside the replay buffer, or `nil` for none.
    public let replayFrameStack: ReplayBuffer.Configuration.FrameStackConfig?
    /// Whether gSDE is used instead of uniform sampling before training starts.
    public let useSDEAtWarmup: Bool
    /// Steps between gSDE noise resamples. `-1` resamples only at the start of each rollout.
    public let sdeSampleFreq: Int
    /// Whether the algorithm supports gSDE.
    public let sdeSupported: Bool

    /// Creates an off-policy configuration. Each parameter sets the property of the same name.
    public init(
        bufferSize: Int = 1_000_000,
        learningStarts: Int = 100,
        batchSize: Int = 256,
        tau: Double = 0.005,
        gamma: Double = 0.99,
        trainFrequency: TrainFrequency = TrainFrequency(frequency: 1, unit: .step),
        gradientSteps: GradientSteps = .fixed(1),
        targetUpdateInterval: Int = 1,
        optimizeMemoryUsage: Bool = false,
        handleTimeoutTermination: Bool = true,
        replayFrameStack: ReplayBuffer.Configuration.FrameStackConfig? = nil,
        useSDEAtWarmup: Bool = false,
        sdeSampleFreq: Int = -1,
        sdeSupported: Bool = true
    ) {
        self.bufferSize = bufferSize
        self.learningStarts = learningStarts
        self.batchSize = batchSize
        self.tau = tau
        self.gamma = gamma
        self.trainFrequency = trainFrequency
        self.gradientSteps = gradientSteps
        self.targetUpdateInterval = targetUpdateInterval
        self.optimizeMemoryUsage = optimizeMemoryUsage
        self.handleTimeoutTermination = handleTimeoutTermination
        self.replayFrameStack = replayFrameStack
        self.useSDEAtWarmup = useSDEAtWarmup
        self.sdeSampleFreq = sdeSampleFreq
        self.sdeSupported = sdeSupported
    }
}
