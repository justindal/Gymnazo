import MLX

/// Stores on-policy rollouts for ``PPO`` and computes returns and advantages with GAE.
struct RolloutBuffer: RolloutBuffering {
    let bufferSize: Int
    let observationSpace: any Space
    let actionSpace: any Space
    /// The number of sub-environments.
    let numEnvs: Int

    private(set) var count: Int = 0

    private let actionDim: Int
    private var observations: [MLXArray]
    private var actions: [MLXArray]
    // One value per environment for each step.
    private var rewards: [Float]
    private var episodeStarts: [Float]
    private var values: [Float]
    private var logProbs: [Float]
    private var advantages: [Float]
    private var returns: [Float]
    // The mask of each action, or `nil` when all actions were allowed.
    private var actionMasks: [[Bool]?]

    /// Creates an empty buffer.
    ///
    /// - Parameters:
    ///   - bufferSize: The number of steps per environment.
    ///   - observationSpace: The observation space.
    ///   - actionSpace: The action space.
    ///   - numEnvs: The number of parallel environments.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` unless `bufferSize` and `numEnvs` are
    ///   positive.
    init(
        bufferSize: Int,
        observationSpace: any Space,
        actionSpace: any Space,
        numEnvs: Int = 1
    ) throws {
        guard bufferSize > 0, numEnvs > 0 else {
            throw GymnazoError.invalidConfiguration(
                "bufferSize and numEnvs must be positive, got \(bufferSize) and \(numEnvs).")
        }
        self.bufferSize = bufferSize
        self.observationSpace = observationSpace
        self.actionSpace = actionSpace
        self.numEnvs = numEnvs
        self.actionDim = Self.actionDimension(actionSpace)
        self.observations = []
        self.actions = []
        self.rewards = []
        self.episodeStarts = []
        self.values = []
        self.logProbs = []
        self.advantages = []
        self.returns = []
        self.actionMasks = []
        self.observations.reserveCapacity(bufferSize)
        self.actions.reserveCapacity(bufferSize)
        self.rewards.reserveCapacity(bufferSize * numEnvs)
        self.episodeStarts.reserveCapacity(bufferSize * numEnvs)
        self.values.reserveCapacity(bufferSize * numEnvs)
        self.logProbs.reserveCapacity(bufferSize * numEnvs)
        self.advantages.reserveCapacity(bufferSize * numEnvs)
        self.returns.reserveCapacity(bufferSize * numEnvs)
        self.actionMasks.reserveCapacity(bufferSize * numEnvs)
    }

    mutating func reset() {
        count = 0
        observations.removeAll(keepingCapacity: true)
        actions.removeAll(keepingCapacity: true)
        rewards.removeAll(keepingCapacity: true)
        episodeStarts.removeAll(keepingCapacity: true)
        values.removeAll(keepingCapacity: true)
        logProbs.removeAll(keepingCapacity: true)
        advantages.removeAll(keepingCapacity: true)
        returns.removeAll(keepingCapacity: true)
        actionMasks.removeAll(keepingCapacity: true)
    }

    mutating func append(_ step: RolloutStep) {
        // Costs nothing when the caller has evaluated the step already.
        eval(
            step.observation, step.action, step.reward,
            step.episodeStart, step.value, step.logProb
        )
        append(
            observation: step.observation,
            output: ActorCriticOutput(
                actions: step.action, values: step.value, logProb: step.logProb),
            rewards: Self.floats(step.reward, numEnvs: numEnvs),
            episodeStarts: Self.floats(step.episodeStart, numEnvs: numEnvs),
            actionMasks: [[Bool]?](repeating: nil, count: numEnvs)
        )
    }

    /// Adds one step with rewards and episode flags that are Swift values already.
    ///
    /// The caller has evaluated `observation` and `output`. `actionMasks` has the mask that each
    /// environment's action was chosen with, or `nil` where all actions were allowed.
    mutating func append(
        observation: MLXArray,
        output: ActorCriticOutput,
        rewards: [Float],
        episodeStarts: [Float],
        actionMasks: [[Bool]?]
    ) {
        precondition(count < bufferSize, "RolloutBuffer is full")
        precondition(
            rewards.count == numEnvs && episodeStarts.count == numEnvs
                && actionMasks.count == numEnvs,
            "RolloutBuffer expected \(numEnvs) rewards, episode starts and action masks")

        observations.append(
            Self.prepareObservation(
                observation,
                observationSpace: observationSpace,
                numEnvs: numEnvs
            ))
        actions.append(
            Self.prepareAction(
                output.actions,
                actionSpace: actionSpace,
                actionDim: actionDim,
                numEnvs: numEnvs
            ))
        self.rewards.append(contentsOf: rewards)
        self.episodeStarts.append(contentsOf: episodeStarts)
        self.actionMasks.append(contentsOf: actionMasks)
        values.append(contentsOf: Self.floats(output.values, numEnvs: numEnvs))
        logProbs.append(contentsOf: Self.floats(output.logProb, numEnvs: numEnvs))
        advantages.append(contentsOf: repeatElement(0, count: numEnvs))
        returns.append(contentsOf: repeatElement(0, count: numEnvs))
        count += 1
    }

    mutating func computeReturnsAndAdvantages(
        lastValues: MLXArray,
        dones: MLXArray,
        gamma: Double,
        gaeLambda: Double
    ) {
        computeReturnsAndAdvantages(
            lastValues: lastValues, dones: Self.floats(dones, numEnvs: numEnvs),
            gamma: gamma, gaeLambda: gaeLambda)
    }

    mutating func computeReturnsAndAdvantages(
        lastValues: MLXArray,
        dones: [Float],
        gamma: Double,
        gaeLambda: Double
    ) {
        guard count > 0 else { return }
        let gamma = Float(gamma)
        let decay = gamma * Float(gaeLambda)
        let lastValues = Self.floats(lastValues, numEnvs: numEnvs)

        for env in 0..<numEnvs {
            var nextNonTerminal = 1 - dones[env]
            var nextValue = lastValues[env]
            var advantage: Float = 0
            for step in stride(from: count - 1, through: 0, by: -1) {
                let index = step * numEnvs + env
                let delta = rewards[index] + gamma * nextValue * nextNonTerminal - values[index]
                advantage = delta + decay * nextNonTerminal * advantage
                advantages[index] = advantage
                returns[index] = advantage + values[index]
                nextNonTerminal = 1 - episodeStarts[index]
                nextValue = values[index]
            }
        }
    }

    func batches(batchSize: Int) -> [RolloutBatch] {
        var generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        return batches(batchSize: batchSize, generator: &generator)
    }

    func batches(batchSize: Int, generator: inout SeededGenerator) -> [RolloutBatch] {
        guard let rollout = prepared() else { return [] }
        return Array(rollout.batches(batchSize: batchSize, generator: &generator))
    }

    func prepared() -> PreparedRollout? {
        guard count > 0 else { return nil }
        let sampleCount = count * numEnvs
        let batch = RolloutBatch(
            observations: MLX.stacked(observations, axis: 0)
                .reshaped([sampleCount] + (observationSpace.shape ?? [])),
            actions: MLX.stacked(actions, axis: 0).reshaped([sampleCount, actionDim]),
            values: MLXArray(values),
            logProbs: MLXArray(logProbs),
            advantages: MLXArray(advantages),
            returns: MLXArray(returns),
            actionMasks: (actionSpace as? Discrete).flatMap {
                actionMaskRows(actionMasks, count: $0.n)
            }
        )
        eval(
            batch.observations, batch.actions, batch.values,
            batch.logProbs, batch.advantages, batch.returns
        )
        return PreparedRollout(batch: batch)
    }

    /// The stored value estimates and returns, flattened.
    func valuesAndReturns() -> (values: [Float], returns: [Float]) {
        (values: values, returns: returns)
    }

    private static func actionDimension(_ actionSpace: any Space) -> Int {
        if let box = boxSpace(from: actionSpace) {
            return box.shape?.reduce(1, *) ?? 1
        }
        if actionSpace is Discrete {
            return 1
        }
        if let multiDiscrete = actionSpace as? MultiDiscrete {
            return multiDiscrete.shape?.reduce(1, *) ?? 1
        }
        if let multiBinary = actionSpace as? MultiBinary {
            return multiBinary.shape?.reduce(1, *) ?? 1
        }
        return actionSpace.shape?.reduce(1, *) ?? 1
    }

    private static func prepareAction(
        _ action: MLXArray,
        actionSpace: any Space,
        actionDim: Int,
        numEnvs: Int
    ) -> MLXArray {
        if boxSpace(from: actionSpace) != nil {
            return action.asType(.float32).reshaped([numEnvs, actionDim])
        }
        if actionSpace is Discrete {
            return action.asType(.int32).reshaped([numEnvs, 1])
        }
        if actionSpace is MultiDiscrete {
            return action.asType(.int32).reshaped([numEnvs, actionDim])
        }
        if actionSpace is MultiBinary {
            return action.asType(.float32).reshaped([numEnvs, actionDim])
        }
        return action.reshaped([numEnvs, actionDim])
    }

    private static func prepareObservation(
        _ observation: MLXArray,
        observationSpace: any Space,
        numEnvs: Int
    ) -> MLXArray {
        let shape = observationSpace.shape ?? []
        return observation.reshaped([numEnvs] + shape)
    }

    private static func floats(_ array: MLXArray, numEnvs: Int) -> [Float] {
        let values = array.asType(.float32).asArray(Float.self)
        precondition(
            values.count == numEnvs,
            "RolloutBuffer expected \(numEnvs) values, got shape \(array.shape)")
        return values
    }
}
