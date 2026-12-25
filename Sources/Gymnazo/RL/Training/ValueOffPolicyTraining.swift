import MLX

struct ValueActionBatch {
    let actions: [PolicyAction]
    let replay: MLXArray
}

protocol ValueOffPolicyTraining: QueuedAgent {
    var timesteps: Int { get set }
    var totalTimesteps: Int { get set }
    var progressRemaining: Double { get set }
    var shouldContinue: Bool { get set }
    var buffer: ReplayBuffer? { get set }
    var randomSeed: UInt64? { get }
    var callbackRunner: CallbackRunner? { get }
    var gradientRounds: GradientRounds { get set }
    var valueConfig: OffPolicyConfig { get }
    var valueExplorationRate: Double { get }
    var valueObservationSpace: any Space { get }
    func beginSession() throws
    func endSession()
    func setupBuffer(numEnvs: Int) throws
    func prepareValueCollection(numEnvs: Int) throws
    /// Chooses one action for each of the `count` rows of `obs`.
    func valueActions(obs: MLXArray, count: Int, frame: Int) throws -> ValueActionBatch
    func resetValueNoise(dones: [Bool])
    /// Called after each frame, before any training, with the number of new transitions.
    func collectedTransitions(_ count: Int) throws
    func trainValues(gradientSteps: Int, batchSize: Int, callbacks: LearnCallbacks?) async throws
        -> Bool
}

extension ValueOffPolicyTraining {
    func collectedTransitions(_ count: Int) throws {}

    func reportTraining(_ metrics: [String: Double]?, callbacks: LearnCallbacks?) async {
        guard let metrics else { return }
        await callbacks?.onTrain?(metrics)
        callbackRunner?.trained(metrics)
    }

    /// Waits for the gradient steps that are still running and reports the last round.
    func finishGradientRounds(callbacks: LearnCallbacks?) async throws {
        await reportTraining(try gradientRounds.finish(), callbacks: callbacks)
    }

    func learnValues<Environment: ValueEnvironment>(
        environments: [Environment],
        totalTimesteps: Int,
        callbacks: LearnCallbacks?,
        resetProgress: Bool
    ) async throws
    where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
        try beginSession()
        defer { endSession() }
        var vector = try SyncValueVectorEnvironment(
            environments: environments, autoresetMode: .sameStep)
        defer { vector.close() }
        let config = valueConfig
        guard vector.numEnvs == 1 || (!config.optimizeMemoryUsage && config.replayFrameStack == nil)
        else {
            throw GymnazoError.invalidConfiguration(
                "Vector training requires independent replay observations without frame compression."
            )
        }
        guard totalTimesteps > 0 else {
            throw GymnazoError.invalidConfiguration("Training timesteps must be positive.")
        }
        self.totalTimesteps = totalTimesteps
        if resetProgress { timesteps = 0 }
        progressRemaining = max(0, 1 - Double(timesteps) / Double(totalTimesteps))
        shouldContinue = true
        try setupBuffer(numEnvs: vector.numEnvs)
        try prepareValueCollection(numEnvs: vector.numEnvs)
        if let info = buffer?.allocationInfo, info.wasCapped {
            await callbacks?.onBufferAllocated?(info)
        }
        func encode(_ observations: [TensorValue<Float>]) throws -> MLXArray {
            try trainingInput(observations, for: valueObservationSpace)
        }
        var obs = try encode(
            vector.reset(seed: environmentSeed(randomSeed, timesteps: timesteps)).observations)
        var episodeRewards = [Double](repeating: 0, count: vector.numEnvs)
        var episodeLengths = [Int](repeating: 0, count: vector.numEnvs)
        var frames = 0
        var episodesSinceTrain = 0
        var stepsSinceTrain = 0
        while timesteps < totalTimesteps {
            try Task.checkCancellation()
            await runWaitingCalls()
            guard shouldContinue else { break }
            let actions = try valueActions(obs: obs, count: vector.numEnvs, frame: frames)
            let typedActions = try actions.actions.map(Environment.Action.policyValue)
            let result = try vector.step(typedActions)
            let nextObs = try encode(
                result.observations.indices.map {
                    result.finalObservations[$0] ?? result.observations[$0]
                })
            try buffer?.addBatch(
                obs: obs,
                actions: actions.replay.reshaped([vector.numEnvs, -1], stream: .cpu),
                rewards: MLXArray(result.rewards.map(Float.init)),
                nextObs: nextObs,
                terminations: result.terminations,
                truncations: result.truncations
            )
            let dones = zip(result.terminations, result.truncations).map { $0 || $1 }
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
            // The next frame starts where this one ended, except in environments that were reset.
            obs = dones.contains(true) ? try encode(result.observations) : nextObs
            let previousTimesteps = timesteps
            timesteps += vector.numEnvs
            try collectedTransitions(vector.numEnvs)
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

/// Encodes one observation per environment the way the policy sees them everywhere else.
func trainingInput(_ observations: [TensorValue<Float>], for space: any Space) throws -> MLXArray {
    guard observations.allSatisfy({ $0.shape == space.shape }) else {
        throw GymnazoError.invalidState(
            "Training observations must match the policy observation shape.")
    }
    return try policyInput(observations, for: space)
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
