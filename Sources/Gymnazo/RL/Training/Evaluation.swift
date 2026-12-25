import Foundation
import MLX

/// Result of evaluating a policy on an environment.
public struct EvaluationResult: Sendable {
    /// Mean episode return.
    public let meanReward: Double
    /// Standard deviation of episode returns.
    public let stdReward: Double
    /// Mean episode length.
    public let meanEpisodeLength: Double
    /// Standard deviation of episode lengths.
    public let stdEpisodeLength: Double
    /// The return of each episode.
    public let episodeRewards: [Double]
    /// The length of each episode.
    public let episodeLengths: [Int]
    /// Fraction of successful episodes, or `nil` when the environment reports no success.
    public let successRate: Double?

    /// Creates an evaluation result.
    public init(
        meanReward: Double,
        stdReward: Double,
        meanEpisodeLength: Double,
        stdEpisodeLength: Double,
        episodeRewards: [Double],
        episodeLengths: [Int],
        successRate: Double?
    ) {
        self.meanReward = meanReward
        self.stdReward = stdReward
        self.meanEpisodeLength = meanEpisodeLength
        self.stdEpisodeLength = stdEpisodeLength
        self.episodeRewards = episodeRewards
        self.episodeLengths = episodeLengths
        self.successRate = successRate
    }
}

/// Evaluates a policy on an environment.
///
/// - Parameters:
///   - policy: The policy to evaluate.
///   - env: The environment to evaluate on.
///   - nEvalEpisodes: Number of episodes to run.
///   - deterministic: Whether to use deterministic actions.
///   - render: Whether to render the environment during evaluation.
/// - Returns: Evaluation statistics.
func evaluatePolicy(
    policy: some Policy,
    env: inout any Env,
    nEvalEpisodes: Int = 10,
    deterministic: Bool = true,
    render: Bool = false
) throws -> EvaluationResult {
    try runEvaluation(env: &env, episodes: nEvalEpisodes, render: render) { observation, _ in
        policy.predict(observation: observation, deterministic: deterministic)
    }
}

/// Runs episodes with the actions that `selectAction` returns for each observation and action mask.
///
/// - Parameter maskedActionCount: The number of actions when the agent follows action masks, or
///   `nil` to pass no masks on.
func runEvaluation(
    env: inout any Env,
    episodes: Int,
    render: Bool,
    maskedActionCount: Int? = nil,
    action selectAction: (MLXArray, [Bool]?) -> MLXArray
) throws -> EvaluationResult {
    let space = env.observationSpace
    func check(_ observation: MLXArray) throws -> MLXArray {
        // Packed Dict and Tuple observations have no shape to compare with.
        space.shape == nil ? observation : try requireObservation(observation, in: space)
    }
    func mask(_ info: Info, terminated: Bool = false) throws -> [Bool]? {
        try maskedActionCount.flatMap { try info.actionMask(count: $0, terminated: terminated) }
    }
    var recorder = EvaluationRecorder()
    for _ in 0..<episodes {
        let reset = try env.reset()
        var obs = try check(reset.obs)
        var actionMask = try mask(reset.info)
        var done = false
        var reward: Double = 0
        var length = 0
        var success: Bool?

        while !done {
            let action = selectAction(obs, actionMask)
            eval(action)
            let step = try env.step(action)
            reward += step.reward
            length += 1
            done = step.terminated || step.truncated
            obs = try check(step.obs)
            actionMask = try mask(step.info, terminated: step.terminated)
            success = step.info["is_success"]?.bool ?? success

            if render {
                try env.render()
            }
        }
        recorder.append(reward: reward, length: length, success: success)
    }
    return recorder.result
}

/// Collects per-episode results and summarizes them.
struct EvaluationRecorder {
    private var rewards: [Double] = []
    private var lengths: [Int] = []
    private var successes: [Bool] = []

    mutating func append(reward: Double, length: Int, success: Bool?) {
        rewards.append(reward)
        lengths.append(length)
        if let success { successes.append(success) }
    }

    var result: EvaluationResult {
        let rewardStats = computeStats(rewards)
        let lengthStats = computeStats(lengths.map(Double.init))
        return EvaluationResult(
            meanReward: rewardStats.mean,
            stdReward: rewardStats.std,
            meanEpisodeLength: lengthStats.mean,
            stdEpisodeLength: lengthStats.std,
            episodeRewards: rewards,
            episodeLengths: lengths,
            successRate: successes.isEmpty
                ? nil : Double(successes.filter { $0 }.count) / Double(successes.count)
        )
    }
}

/// Tracks episode statistics during training.
public final class EpisodeMonitor {
    private var currentReward: Double = 0
    private var currentLength: Int = 0
    private var recentRewards: RingBuffer<Double>
    private var recentLengths: RingBuffer<Int>
    private var totalEpisodes: Int = 0

    /// Creates an episode monitor with a specified window size.
    ///
    /// - Parameter windowSize: Number of recent episodes to track for statistics.
    public init(windowSize: Int = 100) {
        self.recentRewards = RingBuffer(capacity: windowSize)
        self.recentLengths = RingBuffer(capacity: windowSize)
    }

    /// Records a step reward.
    ///
    /// - Parameter reward: The reward received at this step.
    public func step(reward: Double) {
        currentReward += reward
        currentLength += 1
    }

    /// Marks the end of an episode and returns its statistics.
    ///
    /// - Returns: Tuple of episode reward and length.
    @discardableResult
    public func episodeEnd() -> (reward: Double, length: Int) {
        let result = (currentReward, currentLength)
        recentRewards.append(currentReward)
        recentLengths.append(currentLength)
        totalEpisodes += 1
        currentReward = 0
        currentLength = 0
        return result
    }

    /// Records a finished episode.
    ///
    /// - Parameters:
    ///   - reward: Total episode reward.
    ///   - length: Number of steps in the episode.
    public func record(reward: Double, length: Int) {
        recentRewards.append(reward)
        recentLengths.append(length)
        totalEpisodes += 1
    }

    /// Resets the monitor state.
    public func reset() {
        currentReward = 0
        currentLength = 0
        recentRewards.clear()
        recentLengths.clear()
        totalEpisodes = 0
    }

    /// Mean reward over recent episodes.
    public var meanReward: Double {
        recentRewards.isEmpty ? 0 : recentRewards.reduce(0, +) / Double(recentRewards.count)
    }

    /// Standard deviation of reward over recent episodes.
    public var stdReward: Double {
        computeStats(Array(recentRewards)).std
    }

    /// Mean episode length over recent episodes.
    public var meanLength: Double {
        recentLengths.isEmpty ? 0 : Double(recentLengths.reduce(0, +)) / Double(recentLengths.count)
    }

    /// Number of episodes recorded.
    public var numEpisodes: Int { totalEpisodes }

    /// Number of episodes in the current window.
    public var windowCount: Int { recentRewards.count }
}

/// A ring buffer for storing recent values.
struct RingBuffer<T>: Sequence {
    private var storage: [T?]
    private var head: Int = 0
    private var _count: Int = 0

    /// Creates a ring buffer with specified capacity.
    ///
    /// - Parameter capacity: Maximum number of elements.
    init(capacity: Int) {
        precondition(capacity > 0)
        self.storage = Array(repeating: nil, count: capacity)
    }

    /// Appends an element, overwriting oldest if at capacity.
    ///
    /// - Parameter element: The element to append.
    mutating func append(_ element: T) {
        storage[head] = element
        head = (head + 1) % storage.count
        if _count < storage.count {
            _count += 1
        }
    }

    /// Clears all elements.
    mutating func clear() {
        storage = Array(repeating: nil, count: storage.count)
        head = 0
        _count = 0
    }

    /// Number of elements currently stored.
    var count: Int { _count }

    /// Whether the buffer is empty.
    var isEmpty: Bool { _count == 0 }

    /// Maximum capacity.
    var capacity: Int { storage.count }

    func makeIterator() -> AnyIterator<T> {
        var index = 0
        return AnyIterator {
            guard index < self._count else { return nil }
            let storageIndex =
                (self.head - self._count + index + self.storage.count) % self.storage.count
            index += 1
            return self.storage[storageIndex]
        }
    }
}

private func computeStats(_ values: [Double]) -> (mean: Double, std: Double) {
    guard !values.isEmpty else { return (0, 0) }

    let mean = values.reduce(0, +) / Double(values.count)

    guard values.count > 1 else { return (mean, 0) }

    let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count)
    let std = variance.squareRoot()

    return (mean, std)
}
