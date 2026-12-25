/// The name of a training, episode, evaluation or timing metric.
///
/// Use it to read the metrics that ``LearnCallbacks/onTrain`` receives, and to record and read
/// them with a ``Logger``:
///
/// ```swift
/// let callbacks = LearnCallbacks(onTrain: { metrics in
///     if let loss = metrics[.loss] { print(loss) }
/// })
/// ```
///
/// Add your own names in an extension:
///
/// ```swift
/// extension MetricKey {
///     static let coinsCollected = MetricKey("rollout/coins_collected")
/// }
/// ```
public struct MetricKey: RawRepresentable, Hashable, Sendable {
    /// The name in logs, such as `train/loss`.
    public let rawValue: String

    /// Creates a key from its name in logs, such as `train/loss`.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Creates a key from its name in logs, such as `train/loss`.
    public init(_ name: String) {
        self.init(rawValue: name)
    }
}

// MARK: - Training

extension MetricKey {
    /// The total loss. ``TD3`` reports ``criticLoss`` and ``actorLoss`` instead.
    public static let loss = MetricKey(LogKey.Train.loss)
    /// The policy loss of ``PPO``.
    public static let policyLoss = MetricKey(LogKey.Train.policyLoss)
    /// The value function loss of ``PPO``.
    public static let valueLoss = MetricKey(LogKey.Train.valueLoss)
    /// The entropy loss of ``PPO``.
    public static let entropyLoss = MetricKey(LogKey.Train.entropyLoss)
    /// The actor loss of ``SAC`` and ``TD3``.
    public static let actorLoss = MetricKey(LogKey.Train.actorLoss)
    /// The critic loss of ``SAC`` and ``TD3``.
    public static let criticLoss = MetricKey(LogKey.Train.criticLoss)
    /// The temporal difference error of ``DQN``.
    public static let tdError = MetricKey("train/td_error")
    /// The mean Q-value of ``DQN``.
    public static let meanQValue = MetricKey("train/mean_q_value")
    /// The current learning rate.
    public static let learningRate = MetricKey(LogKey.Train.learningRate)
    /// The entropy coefficient of ``PPO`` and ``SAC``.
    public static let entCoef = MetricKey(LogKey.Train.entCoef)
    /// The approximate KL divergence between the old and new policies of ``PPO``.
    public static let approxKL = MetricKey(LogKey.Train.approxKL)
    /// The fraction of samples whose policy ratio ``PPO`` clipped.
    public static let clipFraction = MetricKey(LogKey.Train.clipFraction)
    /// How much of the returns' variance the value function of ``PPO`` explains, at most 1.
    public static let explainedVariance = MetricKey("train/explained_variance")
    /// The number of gradient updates of ``PPO``.
    public static let nUpdates = MetricKey(LogKey.Train.nUpdates)
}

// MARK: - Episodes, evaluation and timing

extension MetricKey {
    /// The mean return of the latest training episodes.
    public static let meanEpisodeReward = MetricKey(LogKey.Rollout.epRewMean)
    /// The standard deviation of the latest training episodes' returns.
    public static let stdEpisodeReward = MetricKey(LogKey.Rollout.epRewStd)
    /// The mean length of the latest training episodes.
    public static let meanEpisodeLength = MetricKey(LogKey.Rollout.epLenMean)

    /// The mean return of an evaluation by ``EvalCallback``.
    public static let meanEvalReward = MetricKey(LogKey.Eval.meanReward)
    /// The standard deviation of the returns in an evaluation by ``EvalCallback``.
    public static let stdEvalReward = MetricKey(LogKey.Eval.stdReward)
    /// The mean episode length of an evaluation by ``EvalCallback``.
    public static let meanEvalEpisodeLength = MetricKey(LogKey.Eval.meanEpLength)

    /// Timesteps per second.
    public static let fps = MetricKey(LogKey.Time.fps)
    /// The number of timesteps taken so far.
    public static let totalTimesteps = MetricKey(LogKey.Time.totalTimesteps)
    /// Seconds since training started.
    public static let timeElapsed = MetricKey(LogKey.Time.timeElapsed)
    /// The number of training iterations completed.
    public static let iterations = MetricKey(LogKey.Time.iterations)
}

// MARK: - Lookup

extension Dictionary where Key == String, Value == Double {
    /// Returns a training metric, or `nil` when the algorithm doesn't report it.
    ///
    /// ``PPO`` reports names as they appear in logs, such as `train/loss`, and the other
    /// algorithms report short names, such as `loss`. This finds both.
    public subscript(metric: MetricKey) -> Double? {
        self[metric.rawValue]
            ?? first { CallbackRunner.logKey(for: $0.key) == metric.rawValue }?.value
    }
}

extension Logger {
    /// Records a scalar value.
    public func record(_ metric: MetricKey, value: Double) {
        record(metric.rawValue, value: value)
    }

    /// Records a string value.
    public func record(_ metric: MetricKey, value: String) {
        record(metric.rawValue, value: value)
    }

    /// Returns the latest value recorded for `metric`, or `nil` if there is none.
    public func getLatest(_ metric: MetricKey) -> Double? {
        getLatest(metric.rawValue)
    }
}

extension StandardLogger {
    /// Returns every value written for `metric`, with its timestep.
    public func getHistory(_ metric: MetricKey) -> [(step: Int, value: Double)] {
        getHistory(metric.rawValue)
    }
}
