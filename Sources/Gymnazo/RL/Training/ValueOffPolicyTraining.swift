import MLX

struct ValueActionBatch {
    let actions: [PolicyAction]
    let replay: MLXArray
}

protocol ValueOffPolicyTraining: VectorLearner {
    var timesteps: Int { get set }
    var totalTimesteps: Int { get set }
    var progressRemaining: Double { get set }
    var buffer: ReplayBuffer? { get set }
    var randomSeed: UInt64? { get }
    var gradientRounds: GradientRounds { get set }
    var valueConfig: OffPolicyConfig { get }
    var valueExplorationRate: Double { get }
    func setupBuffer(numEnvs: Int) throws
    func prepareValueCollection(numEnvs: Int) throws
    /// Chooses one action for each row of `obs`, with one mask per row.
    func valueActions(
        obs: MLXArray, actionMasks: [[Bool]?], frame: Int
    ) throws -> ValueActionBatch
    func resetValueNoise(dones: [Bool])
    /// Called after each frame, before any training, with the number of new transitions.
    func collectedTransitions(_ count: Int) throws
    /// Called at the end of training, after the last gradient step.
    func gradientStepsFinished()
    func trainValues(gradientSteps: Int, batchSize: Int, callbacks: LearnCallbacks?) async throws
        -> Bool
}

extension ValueOffPolicyTraining {
    func collectedTransitions(_ count: Int) throws {}
    func gradientStepsFinished() {}

    func reportTraining(_ metrics: [String: Double]?, callbacks: LearnCallbacks?) async {
        guard let metrics else { return }
        await callbacks?.onTrain?(metrics)
        callbackRunner?.trained(metrics)
    }

    /// Waits for the gradient steps that are still running and reports the last round.
    func finishGradientRounds(callbacks: LearnCallbacks?) async throws {
        let metrics = try gradientRounds.finish()
        gradientStepsFinished()
        await reportTraining(metrics, callbacks: callbacks)
    }

    func train<Vector: TrainingVector>(
        on vector: inout Vector, totalTimesteps: Int, callbacks: LearnCallbacks?,
        resetProgress: Bool
    ) async throws {
        let config = valueConfig
        guard vector.count == 1 || (!config.optimizeMemoryUsage && config.replayFrameStack == nil)
        else {
            throw GymnazoError.invalidConfiguration(
                "Vector training requires independent replay observations without frame compression."
            )
        }
        self.totalTimesteps = totalTimesteps
        if resetProgress { timesteps = 0 }
        progressRemaining = max(0, 1 - Double(timesteps) / Double(totalTimesteps))
        shouldContinue = true
        try setupBuffer(numEnvs: vector.count)
        try prepareValueCollection(numEnvs: vector.count)
        if let info = buffer?.allocationInfo, info.wasCapped {
            await callbacks?.onBufferAllocated?(info)
        }
        let start = try await vector.reset(
            seed: environmentSeed(randomSeed, timesteps: timesteps), isolation: self)
        var obs = start.observations
        var actionMasks = start.actionMasks
        var episodeRewards = [Double](repeating: 0, count: vector.count)
        var episodeLengths = [Int](repeating: 0, count: vector.count)
        var frames = 0
        var episodesSinceTrain = 0
        var stepsSinceTrain = 0
        while timesteps < totalTimesteps {
            try Task.checkCancellation()
            await runWaitingCalls()
            guard shouldContinue else { break }
            let actions = try valueActions(obs: obs, actionMasks: actionMasks, frame: frames)
            let result = try await vector.step(actions.actions, isolation: self)
            try buffer?.addBatch(
                obs: obs,
                actions: actions.replay.reshaped([vector.count, -1], stream: .cpu),
                rewards: MLXArray(result.rewards.map(Float.init)),
                nextObs: result.nextObservations,
                terminations: result.terminations,
                truncations: result.truncations,
                nextActionMasks: result.nextActionMasks
            )
            let dones = result.dones
            for index in dones.indices {
                episodeRewards[index] += result.rewards[index]
                episodeLengths[index] += 1
                if dones[index] {
                    await callbacks?.onEpisodeEnd?(episodeRewards[index], episodeLengths[index])
                    callbackRunner?.episodeEnded(
                        reward: episodeRewards[index], length: episodeLengths[index])
                    episodeRewards[index] = 0
                    episodeLengths[index] = 0
                    episodesSinceTrain += 1
                }
            }
            resetValueNoise(dones: dones)
            obs = result.observations
            actionMasks = result.actionMasks
            let previousTimesteps = timesteps
            timesteps += vector.count
            try collectedTransitions(vector.count)
            stepsSinceTrain += max(0, timesteps - max(previousTimesteps, config.learningStarts))
            frames += 1
            progressRemaining = max(0, 1 - Double(timesteps) / Double(totalTimesteps))
            if let onStep = callbacks?.onStep,
                !(await onStep(timesteps, totalTimesteps, valueExplorationRate))
            {
                break
            }
            if callbackRunner?.step(timesteps: timesteps) == false { break }
            guard shouldContinue else { break }
            let shouldTrain =
                config.trainFrequency.unit == .step
                ? frames.isMultiple(of: config.trainFrequency.frequency)
                : episodesSinceTrain >= config.trainFrequency.frequency
            if shouldTrain && timesteps >= config.learningStarts {
                let gradientSteps: Int
                switch config.gradientSteps {
                case .fixed(let count): gradientSteps = count
                case .asCollectedSteps: gradientSteps = stepsSinceTrain
                }
                if try await trainValues(
                    gradientSteps: gradientSteps, batchSize: config.batchSize, callbacks: callbacks)
                {
                    stepsSinceTrain = 0
                    episodesSinceTrain = 0
                }
            }
        }
        try await finishGradientRounds(callbacks: callbacks)
    }
}

func continuousValueActions(_ actions: MLXArray, replay: MLXArray, count: Int) -> ValueActionBatch {
    eval(actions, replay)
    let values = actions.reshaped([-1]).asArray(Float.self)
    let dimension = values.count / count
    return ValueActionBatch(
        actions: (0..<count).map { index in
            .continuous(Array(values[(index * dimension)..<((index + 1) * dimension)]))
        },
        replay: replay
    )
}
