import Foundation
import MLX

/// Forwards training events to callbacks and a logger during one `learn` call.
final class CallbackRunner {
    private let callbacks: CallbackList
    private let logger: (any Logger)?
    private let logInterval: Int
    private let monitor: EpisodeMonitor
    private let startTime = Date()
    private let startTimestep: Int
    private let totalTimesteps: Int
    private var numTimesteps: Int
    private var lastDump: Int
    private var iteration = 0
    private var isCollecting = false

    var recordsMetrics: Bool { logger != nil }

    private var locals: CallbackLocals {
        CallbackLocals(
            numTimesteps: numTimesteps, totalTimesteps: totalTimesteps,
            numEpisodes: monitor.numEpisodes, iteration: iteration)
    }

    init(
        callbacks: [any Callback], agent: TrainingAgent, logInterval: Int,
        startTimestep: Int, totalTimesteps: Int
    ) {
        self.callbacks = CallbackList(callbacks)
        self.logger = agent.logger
        self.monitor = agent.episodes
        self.logInterval = max(1, logInterval)
        self.startTimestep = startTimestep
        self.totalTimesteps = totalTimesteps
        self.numTimesteps = startTimestep
        self.lastDump = startTimestep
        self.callbacks.onAttach(to: agent)
    }

    func start() {
        callbacks.onTrainingStart(locals: locals)
        collectionStarted()
    }

    func collectionStarted() {
        isCollecting = true
        callbacks.onRolloutStart(locals: locals)
    }

    func collectionEnded() {
        iteration += 1
        isCollecting = false
        callbacks.onRolloutEnd(locals: locals)
    }

    func episodeEnded(reward: Double, length: Int) {
        monitor.record(reward: reward, length: length)
    }

    func trained(_ metrics: [String: Double]) {
        for (key, value) in metrics {
            logger?.record(Self.logKey(for: key), value: value)
        }
    }

    /// Throws the error that made a callback stop training.
    func throwCallbackError() throws {
        if let error = callbacks.error { throw error }
    }

    /// Returns `false` when a callback asks to stop training or has failed.
    func step(timesteps: Int) -> Bool {
        numTimesteps = timesteps
        let shouldContinue = callbacks.onStep(locals: locals)
        if numTimesteps - lastDump >= logInterval { dump() }
        return shouldContinue && callbacks.error == nil
    }

    func finish() {
        if isCollecting { collectionEnded() }
        callbacks.onTrainingEnd(locals: locals)
        if numTimesteps > lastDump { dump() }
    }

    private func dump() {
        guard let logger else { return }
        let elapsed = Date().timeIntervalSince(startTime)
        if elapsed > 0 {
            logger.record(
                LogKey.Time.fps, value: Double(numTimesteps - startTimestep) / elapsed)
        }
        logger.record(LogKey.Time.timeElapsed, value: elapsed)
        logger.record(LogKey.Time.totalTimesteps, value: Double(numTimesteps))
        logger.record(LogKey.Time.iterations, value: Double(iteration))
        if monitor.windowCount > 0 {
            logger.record(LogKey.Rollout.epRewMean, value: monitor.meanReward)
            logger.record(LogKey.Rollout.epRewStd, value: monitor.stdReward)
            logger.record(LogKey.Rollout.epLenMean, value: monitor.meanLength)
        }
        logger.dump(step: numTimesteps)
        lastDump = numTimesteps
    }

    /// Maps names such as `criticLoss` to `train/critic_loss`.
    static func logKey(for metric: String) -> String {
        guard !metric.contains("/") else { return metric }
        let characters = Array(metric)
        var key = "train/"
        for (index, character) in characters.enumerated() {
            let startsWord =
                index > 0 && character.isUppercase
                && (characters[index - 1].isLowercase
                    || characters.dropFirst(index + 1).first?.isLowercase == true)
            if startsWord { key.append("_") }
            key.append(character.lowercased())
        }
        return key
    }
}

/// Shared support for running ``Callback`` objects inside an algorithm's actor.
protocol CallbackTraining: Actor {
    var isSessionRunning: Bool { get }
    var timesteps: Int { get }
    var callbackRunner: CallbackRunner? { get set }
    /// The observation space of the agent's networks, or `nil` for an agent without networks.
    var networkObservationSpace: (any Space)? { get }
    /// The number of actions when the agent follows action masks, or `nil` when it ignores them.
    var maskedActionCount: Int? { get }
    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray
    /// Chooses an action that `actionMask` allows. Agents that ignore masks use the default.
    func inferenceAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) -> MLXArray
    func writeCheckpoint(to directory: URL, includeBuffer: Bool) throws
}

extension CallbackTraining {
    var networkObservationSpace: (any Space)? { nil }
    var maskedActionCount: Int? { nil }

    func inferenceAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) -> MLXArray {
        inferenceAction(observation: observation, deterministic: deterministic)
    }

    func startCallbacks(
        _ callbacks: [any Callback], logger: (any Logger)?, logInterval: Int,
        totalTimesteps: Int, resetProgress: Bool, environment: (any Env)? = nil
    ) throws {
        guard !isSessionRunning, callbackRunner == nil else {
            throw GymnazoError.invalidState("Training or evaluation is already running.")
        }
        let agent = TrainingAgent(
            logger: logger,
            episodes: EpisodeMonitor(),
            environment: environment,
            observationSpace: networkObservationSpace,
            maskedActionCount: maskedActionCount,
            predict: {
                self.inferenceAction(observation: $0, actionMask: $1, deterministic: $2)
            },
            save: { try self.writeCheckpoint(to: $0, includeBuffer: false) }
        )
        let runner = CallbackRunner(
            callbacks: callbacks, agent: agent, logInterval: logInterval,
            startTimestep: resetProgress ? 0 : timesteps, totalTimesteps: totalTimesteps)
        callbackRunner = runner
        runner.start()
    }

    func finishCallbacks() {
        callbackRunner?.finish()
        callbackRunner = nil
    }
}
