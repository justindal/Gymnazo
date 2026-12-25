/// Learning rate schedule evaluated with progress remaining in [0, 1].
public protocol LearningRateSchedule: Sendable {
    /// Returns the learning rate when `progressRemaining` of training is left, from 1 to 0.
    func value(at progressRemaining: Double) -> Double
}

/// Constant learning rate schedule.
public struct ConstantLearningRate: LearningRateSchedule, Codable, Sendable {
    /// The learning rate.
    public let value: Double

    /// Creates a schedule that always returns `value`.
    public init(_ value: Double) {
        self.value = value
    }

    public func value(at progressRemaining: Double) -> Double {
        value
    }
}

/// Callbacks for the learn() method to enable UI updates and control flow.
public struct LearnCallbacks: Sendable {
    /// Called after each step with the timesteps taken, the total timesteps and the exploration rate. Return `false` to stop.
    public typealias OnStepCallback = @Sendable (Int, Int, Double) async -> Bool
    /// Called when an episode ends, with its return and length.
    public typealias OnEpisodeEndCallback = @Sendable (Double, Int) async -> Void
    /// Called with the environment's render output when it is a custom snapshot.
    public typealias OnSnapshotCallback = @Sendable (any Sendable) async -> Void
    /// Called after each update with its metrics. Look one up with a ``MetricKey``, such as `metrics[.loss]`.
    public typealias OnTrainCallback = @Sendable ([String: Double]) async -> Void
    /// Called when the replay buffer is allocated, with its requested and effective size.
    public typealias OnBufferAllocatedCallback =
        @Sendable (ReplayBufferAllocationInfo) async -> Void

    /// Called after each step.
    public var onStep: OnStepCallback?
    /// Called when an episode ends.
    public var onEpisodeEnd: OnEpisodeEndCallback?
    /// Called with environment snapshots.
    public var onSnapshot: OnSnapshotCallback?
    /// Called after each update.
    ///
    /// ``DQN``, ``SAC`` and ``TD3`` report a training round when the next one has started, and the
    /// last round before `learn` returns, so that training doesn't wait to read the metrics.
    public var onTrain: OnTrainCallback?
    /// Called when the replay buffer is allocated.
    public var onBufferAllocated: OnBufferAllocatedCallback?
    /// Called when training moves to a new phase.
    public var onPhase: (@Sendable (TrainingPhase) async -> Void)?

    /// Creates a set of callbacks. Leave any of them `nil` to skip it.
    public init(
        onStep: OnStepCallback? = nil,
        onEpisodeEnd: OnEpisodeEndCallback? = nil,
        onSnapshot: OnSnapshotCallback? = nil,
        onTrain: OnTrainCallback? = nil,
        onBufferAllocated: OnBufferAllocatedCallback? = nil,
        onPhase: (@Sendable (TrainingPhase) async -> Void)? = nil
    ) {
        self.onStep = onStep
        self.onEpisodeEnd = onEpisodeEnd
        self.onSnapshot = onSnapshot
        self.onTrain = onTrain
        self.onBufferAllocated = onBufferAllocated
        self.onPhase = onPhase
    }
}

/// Callbacks for the evaluate() method to enable UI updates and control flow.
public struct EvaluateCallbacks: Sendable {
    /// Called after each step. Return `false` to stop.
    public typealias OnStepCallback = @Sendable () async -> Bool
    /// Called when an episode ends, with its return and length.
    public typealias OnEpisodeEndCallback = @Sendable (Double, Int) async -> Void
    /// Called with the environment's render output when it is a custom snapshot.
    public typealias OnSnapshotCallback = @Sendable (any Sendable) async -> Void

    /// Called after each step.
    public var onStep: OnStepCallback?
    /// Called when an episode ends.
    public var onEpisodeEnd: OnEpisodeEndCallback?
    /// Called with environment snapshots.
    public var onSnapshot: OnSnapshotCallback?

    /// Creates a set of callbacks. Leave any of them `nil` to skip it.
    public init(
        onStep: OnStepCallback? = nil,
        onEpisodeEnd: OnEpisodeEndCallback? = nil,
        onSnapshot: OnSnapshotCallback? = nil
    ) {
        self.onStep = onStep
        self.onEpisodeEnd = onEpisodeEnd
        self.onSnapshot = onSnapshot
    }
}
