import Foundation
import MLX

/// Configuration for evaluation callback.
public struct EvalCallbackConfig: Sendable {
    /// Timesteps between evaluations.
    public let evalFreq: Int
    /// Episodes per evaluation.
    public let nEvalEpisodes: Int
    /// Whether evaluation uses deterministic actions.
    public let deterministic: Bool
    /// Whether the environment is rendered during evaluation.
    public let render: Bool
    /// Verbosity level: 0 for failures only, 1 for info.
    public let verbose: Int

    /// Creates an evaluation callback configuration.
    ///
    /// - Parameters:
    ///   - evalFreq: Evaluate every N timesteps.
    ///   - nEvalEpisodes: Number of episodes per evaluation.
    ///   - deterministic: Use deterministic actions during evaluation.
    ///   - render: Render the environment during evaluation.
    ///   - verbose: Verbosity level (0=failures only, 1=info).
    public init(
        evalFreq: Int = 10_000,
        nEvalEpisodes: Int = 5,
        deterministic: Bool = true,
        render: Bool = false,
        verbose: Int = 1
    ) {
        self.evalFreq = evalFreq
        self.nEvalEpisodes = nEvalEpisodes
        self.deterministic = deterministic
        self.render = render
        self.verbose = verbose
    }
}

/// Callback for evaluating the policy periodically during training.
///
/// Evaluates the current policy on a separate evaluation environment and optionally
/// saves the best model based on mean reward.
///
/// If the training environment normalizes observations, wrap `evalEnv` in
/// ``NormalizeObservation`` too. Each evaluation then uses the training statistics.
///
/// Pass it to an algorithm's `learn` to evaluate the agent being trained. When an evaluation
/// fails, `learn` stops and throws the error.
///
/// ```swift
/// let evaluation = EvalCallback(evalEnv: evalEnv, bestModelSavePath: bestURL)
/// try await model.learn(totalTimesteps: 50_000, callbacks: [evaluation])
/// ```
public final class EvalCallback: Callback {
    /// How often and how long to evaluate.
    public let config: EvalCallbackConfig
    /// Where the best policy is saved, or `nil` to not save it.
    public let bestModelSavePath: URL?
    /// Receives logged metrics, if set.
    public var logger: (any Logger)?

    /// The error of the last evaluation, or `nil` when it succeeded.
    public private(set) var error: (any Error)?

    private var evalEnv: any Env
    private var evaluate: ((inout any Env, EvalCallbackConfig) throws -> EvaluationResult)?
    private var save: ((URL) throws -> Void)?
    private var bestMeanReward: Double = -.infinity
    private var bestSavedMeanReward: Double = -.infinity
    private var lastEvalTimestep: Int = 0
    private var evalCount: Int = 0

    /// The best mean reward achieved during evaluation.
    public var bestReward: Double { bestMeanReward }

    /// Number of evaluations performed.
    public var evaluationCount: Int { evalCount }

    /// Creates a callback that evaluates the agent passed to `learn`.
    ///
    /// - Parameters:
    ///   - evalEnv: Environment for evaluation (separate from training).
    ///   - config: Evaluation configuration.
    ///   - bestModelSavePath: Directory for the best agent checkpoint (optional).
    ///   - logger: Logger for evaluation metrics. Defaults to the logger passed to `learn`.
    public init(
        evalEnv: any Env,
        config: EvalCallbackConfig = EvalCallbackConfig(),
        bestModelSavePath: URL? = nil,
        logger: (any Logger)? = nil
    ) {
        self.evalEnv = evalEnv
        self.config = config
        self.bestModelSavePath = bestModelSavePath
        self.logger = logger
    }

    /// Creates a callback that evaluates a given policy, for custom training loops.
    ///
    /// - Parameters:
    ///   - evalEnv: Environment for evaluation (separate from training).
    ///   - policy: The policy to evaluate.
    ///   - config: Evaluation configuration.
    ///   - bestModelSavePath: File for the best policy weights (optional).
    ///   - logger: Logger for recording evaluation metrics.
    public init<P: Policy>(
        evalEnv: any Env,
        policy: P,
        config: EvalCallbackConfig = EvalCallbackConfig(),
        bestModelSavePath: URL? = nil,
        logger: (any Logger)? = nil
    ) {
        self.evalEnv = evalEnv
        self.config = config
        self.bestModelSavePath = bestModelSavePath
        self.logger = logger
        self.evaluate = { env, config in
            try evaluatePolicy(
                policy: policy, env: &env, nEvalEpisodes: config.nEvalEpisodes,
                deterministic: config.deterministic, render: config.render)
        }
        self.save = { try policy.save(to: $0) }
    }

    public func onAttach(to agent: TrainingAgent) {
        if evaluate == nil {
            evaluate = { env, config in
                try agent.evaluate(
                    on: &env, episodes: config.nEvalEpisodes,
                    deterministic: config.deterministic, render: config.render)
            }
            save = { try agent.save(to: $0) }
        }
        if logger == nil { logger = agent.logger }
    }

    public func onTrainingStart(locals: CallbackLocals) {
        lastEvalTimestep = locals.numTimesteps
        error = nil
    }

    public func onStep(locals: CallbackLocals) -> Bool {
        guard let evaluate, locals.numTimesteps - lastEvalTimestep >= config.evalFreq else {
            return true
        }

        lastEvalTimestep = locals.numTimesteps
        evalCount += 1

        let result: EvaluationResult
        do {
            result = try evaluate(&evalEnv, config)
            error = nil
        } catch {
            self.error = error
            return false
        }

        logger?.record(LogKey.Eval.meanReward, value: result.meanReward)
        logger?.record(LogKey.Eval.stdReward, value: result.stdReward)
        logger?.record(LogKey.Eval.meanEpLength, value: result.meanEpisodeLength)

        if config.verbose >= 1 {
            print(
                "Eval \(evalCount): mean_reward=\(String(format: "%.2f", result.meanReward)) +/- \(String(format: "%.2f", result.stdReward))"
            )
        }

        bestMeanReward = max(bestMeanReward, result.meanReward)
        if let savePath = bestModelSavePath,
            result.meanReward > bestSavedMeanReward
        {
            if config.verbose >= 1 {
                print(
                    "Saving model at mean reward \(String(format: "%.2f", result.meanReward))..."
                )
            }
            do {
                try save?(savePath)
                bestSavedMeanReward = result.meanReward
            } catch {
                print("Failed to save the best model: \(error.localizedDescription)")
            }
        }

        return true
    }
}
