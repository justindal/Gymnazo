import Foundation
import MLX

/// Base protocol for buffers (rollout or replay).
public protocol Buffer {
    /// The capacity of the buffer.
    var bufferSize: Int { get }
    /// The observation space of the environment.
    var observationSpace: any Space { get }
    /// The action space of the environment.
    var actionSpace: any Space { get }
    /// The number of parallel environments.
    var numEnvs: Int { get }
    /// The number of stored entries.
    var count: Int { get }

    /// Reset the buffer.
    mutating func reset()
}

extension Buffer {
    /// Whether the buffer holds no entries.
    public var isEmpty: Bool { count == 0 }
    /// Whether the buffer is at capacity.
    public var isFull: Bool { count >= bufferSize }
}

/// Persistence support for buffers.
protocol BufferPersisting: Buffer {
    /// Writes the buffer's contents to `url`.
    func save(to url: URL) throws
    /// Replaces the buffer's contents with those saved at `url`.
    mutating func load(from url: URL) throws
}

/// A single rollout step.
struct RolloutStep {
    /// The observation the action was taken in.
    let observation: MLXArray
    /// The action taken.
    let action: MLXArray
    /// The reward received.
    let reward: MLXArray
    /// Whether the observation starts an episode.
    let episodeStart: MLXArray
    /// The critic's value estimate for the observation.
    let value: MLXArray
    /// The log probability of the action.
    let logProb: MLXArray

    /// Creates a value from its fields.
    init(
        observation: MLXArray,
        action: MLXArray,
        reward: MLXArray,
        episodeStart: MLXArray,
        value: MLXArray,
        logProb: MLXArray
    ) {
        self.observation = observation
        self.action = action
        self.reward = reward
        self.episodeStart = episodeStart
        self.value = value
        self.logProb = logProb
    }
}

/// A sampled rollout batch.
struct RolloutBatch {
    /// The observations in the batch.
    let observations: MLXArray
    /// The actions in the batch.
    let actions: MLXArray
    /// The value estimates at collection time.
    let values: MLXArray
    /// The action log probabilities at collection time.
    let logProbs: MLXArray
    /// The estimated advantages.
    let advantages: MLXArray
    /// The estimated returns.
    let returns: MLXArray
    /// One row of allowed actions per observation, or `nil` when all actions were allowed.
    let actionMasks: MLXArray?

    /// Creates a value from its fields.
    init(
        observations: MLXArray,
        actions: MLXArray,
        values: MLXArray,
        logProbs: MLXArray,
        advantages: MLXArray,
        returns: MLXArray,
        actionMasks: MLXArray? = nil
    ) {
        self.observations = observations
        self.actions = actions
        self.values = values
        self.logProbs = logProbs
        self.advantages = advantages
        self.returns = returns
        self.actionMasks = actionMasks
    }
}

/// Rollout buffer protocol for on-policy algorithms.
protocol RolloutBuffering: Buffer {
    mutating func append(_ step: RolloutStep)

    mutating func computeReturnsAndAdvantages(
        lastValues: MLXArray,
        dones: MLXArray,
        gamma: Double,
        gaeLambda: Double
    )

    func batches(batchSize: Int) -> [RolloutBatch]
}
