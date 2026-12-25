import Foundation
import MLX

/// The agent being trained, as seen by a ``Callback``.
///
/// Algorithms pass one to ``Callback/onAttach(to:)`` before training starts. It stays
/// valid only while that training run is active.
public final class TrainingAgent {
    /// The logger passed to `learn`, if any.
    public let logger: (any Logger)?

    /// Rewards and lengths of recently finished training episodes.
    public let episodes: EpisodeMonitor

    private let environment: (any Env)?
    private let observationSpace: (any Space)?
    private let predictAction: (MLXArray, Bool) -> MLXArray
    private let saveCheckpoint: (URL) throws -> Void

    init(
        logger: (any Logger)?,
        episodes: EpisodeMonitor,
        environment: (any Env)?,
        observationSpace: (any Space)?,
        predict: @escaping (MLXArray, Bool) -> MLXArray,
        save: @escaping (URL) throws -> Void
    ) {
        self.logger = logger
        self.episodes = episodes
        self.environment = environment
        self.observationSpace = observationSpace
        self.predictAction = predict
        self.saveCheckpoint = save
    }

    /// Returns the agent's current action for an observation, ready to pass to `step`.
    ///
    /// - Parameters:
    ///   - observation: An environment observation.
    ///   - deterministic: Whether to return the best known action instead of exploring.
    public func predict(observation: MLXArray, deterministic: Bool = true) -> MLXArray {
        predictAction(observation, deterministic)
    }

    /// Runs the current policy on a separate environment.
    ///
    /// ``NormalizeObservation`` and ``NormalizeReward`` wrappers around `env` take the statistics
    /// of the matching wrappers around the training environment, and don't update them during the
    /// evaluation. Training on `environments` has no statistics to copy.
    ///
    /// - Parameters:
    ///   - env: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: Whether to use deterministic actions.
    ///   - render: Whether to render the environment during evaluation.
    /// - Returns: Evaluation statistics.
    /// - Throws: ``GymnazoError`` when the environment's observations don't fit the agent.
    public func evaluate(
        on env: inout any Env,
        episodes: Int = 10,
        deterministic: Bool = true,
        render: Bool = false
    ) throws -> EvaluationResult {
        if let observationSpace {
            try requireMatchingSpace(
                env.observationSpace, agent: observationSpace, role: "observation")
        }
        return try NormalizationCheckpoint.withStatistics(of: environment, on: &env) { env in
            try runEvaluation(env: &env, episodes: episodes, render: render) {
                predictAction($0, deterministic)
            }
        }
    }

    /// Saves a checkpoint directory that the algorithm's `load(from:)` can read.
    ///
    /// The replay buffer is left out to keep periodic checkpoints small.
    ///
    /// - Parameter directory: The directory to create or overwrite.
    public func save(to directory: URL) throws {
        try saveCheckpoint(directory)
    }
}
