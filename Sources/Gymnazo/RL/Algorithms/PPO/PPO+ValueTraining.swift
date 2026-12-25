import MLX

extension PPO {
    /// Trains PPO using batched typed environments and per-environment advantages.
    ///
    /// `nSteps` counts vector frames per rollout. Timesteps count individual
    /// transitions; a final full frame may exceed the target by fewer than the
    /// number of environments. Typed environments do not produce snapshot callbacks.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of individual transitions.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart progress and update counters.
    /// - Throws: If an environment, action conversion, or configuration is invalid.
    public func learn<Environment: ValueEnvironment>(
        environments: [Environment],
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws
    where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
        try await learn(
            on: {
                try TypedTrainingVector(
                    environments, space: policy.observationSpace,
                    maskedActionCount: maskedActionCount)
            },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }
}

extension PPO: VectorLearner {
    func train<Vector: TrainingVector>(
        on vector: inout Vector, totalTimesteps: Int, callbacks: LearnCallbacks?,
        resetProgress: Bool
    ) async throws {
        self.totalTimesteps = totalTimesteps
        if resetProgress {
            timesteps = 0
            updates = 0
        }
        progressRemaining = max(0, 1 - Double(timesteps) / Double(totalTimesteps))
        shouldContinue = true
        let start = try await vector.reset(
            seed: environmentSeed(randomSeed, timesteps: timesteps), isolation: self)
        var obs = start.observations
        var actionMasks = start.actionMasks
        var episodeStarts = [Float](repeating: 1, count: vector.count)
        var episodeRewards = [Double](repeating: 0, count: vector.count)
        var episodeLengths = [Int](repeating: 0, count: vector.count)
        var rollout = try RolloutBuffer(
            bufferSize: config.nSteps, observationSpace: policy.observationSpace,
            actionSpace: policy.actionSpace, numEnvs: vector.count
        )
        while timesteps < totalTimesteps && shouldContinue {
            try Task.checkCancellation()
            rollout.reset()
            if config.useSDE {
                policy.resetNoise(nEnvs: vector.count, key: nextKey(for: &key))
            }
            for frame in 0..<config.nSteps {
                try Task.checkCancellation()
                await runWaitingCalls()
                guard timesteps < totalTimesteps && shouldContinue else { break }
                if config.useSDE && config.sdeSampleFreq > 0
                    && frame.isMultiple(of: config.sdeSampleFreq)
                {
                    policy.resetNoise(nEnvs: vector.count, key: nextKey(for: &key))
                }
                policy.ensureTrainingMode(false)
                let output = sampleActions(
                    obs: obs, actionMasks: actionMasks, key: nextKey(for: &key))
                let batchActions = environmentActions(output.actions, count: vector.count)
                try MLXEval.evaluate(
                    batchActions, output.actions, output.values, output.logProb)
                let actions = try policyActions(batchActions, count: vector.count)
                let result = try await vector.step(actions, isolation: self)
                var rewards = result.rewards.map(Float.init)
                let bootstrapTruncations = zip(result.terminations, result.truncations).map {
                    PPOMath.shouldBootstrap(terminated: $0, truncated: $1)
                }
                if bootstrapTruncations.contains(true) {
                    let values = policy.predictValues(obs: result.nextObservations)
                        .asArray(Float.self)
                    for index in rewards.indices {
                        rewards[index] = PPOMath.reward(
                            rewards[index], terminated: result.terminations[index],
                            truncated: result.truncations[index], gamma: config.gamma,
                            terminalValue: values[index])
                    }
                }
                rollout.append(
                    observation: obs, output: output, rewards: rewards,
                    episodeStarts: episodeStarts, actionMasks: actionMasks)
                for index in 0..<vector.count {
                    episodeRewards[index] += result.rewards[index]
                    episodeLengths[index] += 1
                    let done = result.terminations[index] || result.truncations[index]
                    episodeStarts[index] = done ? 1 : 0
                    if done {
                        await callbacks?.onEpisodeEnd?(episodeRewards[index], episodeLengths[index])
                        callbackRunner?.episodeEnded(
                            reward: episodeRewards[index], length: episodeLengths[index])
                        episodeRewards[index] = 0
                        episodeLengths[index] = 0
                    }
                }
                obs = result.observations
                actionMasks = result.actionMasks
                timesteps += vector.count
                progressRemaining = max(0, 1 - Double(timesteps) / Double(totalTimesteps))
                if let onStep = callbacks?.onStep,
                    !(await onStep(timesteps, totalTimesteps, 0))
                {
                    shouldContinue = false
                }
                if shouldContinue && callbackRunner?.step(timesteps: timesteps) == false {
                    shouldContinue = false
                }
            }
            guard shouldContinue, rollout.count > 0 else { break }
            rollout.computeReturnsAndAdvantages(
                lastValues: policy.predictValues(obs: obs),
                dones: episodeStarts, gamma: config.gamma, gaeLambda: config.gaeLambda
            )
            try await train(rolloutBuffer: rollout, callbacks: callbacks)
        }
    }
}
