import Dispatch
import MLX
import MLXNN
import MLXOptimizers

/// Proximal Policy Optimization (PPO) — an on-policy actor-critic algorithm.
///
/// PPO collects fixed-length rollout trajectories and optimizes a clipped surrogate
/// objective to constrain policy updates. It supports discrete, continuous,
/// multi-discrete, and multi-binary action spaces, and optionally State-Dependent
/// Exploration (SDE).
///
/// ## Usage
/// ```swift
/// let model = try PPO(env: try await Gymnazo.make("CartPole"))
/// try await model.learn(totalTimesteps: 100_000, callbacks: nil)
/// let action = try await model.act(observation: [0, 0, 0, 0])
/// ```
///
/// When an environment with discrete actions reports an ``EnvInfoKey/actionMask``, the agent only
/// chooses and learns from allowed actions. Turn that off with ``PPOConfig/usesActionMasks``.
public actor PPO: QueuedAgent {
    nonisolated let queue = DispatchSerialQueue(label: "Gymnazo.PPO")
    var nextWaitingCalls = DispatchTime.now()

    /// Runs the agent on its own queue, so training never blocks Swift's shared threads.
    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    /// PPO hyperparameters.
    public nonisolated let config: PPOConfig
    /// Policy architecture.
    public nonisolated let policyConfig: PPOPolicyConfig

    var env: (any Env)?
    let policy: PPOPolicy
    var optimizer: Adam
    let learningRate: any LearningRateSchedule
    let randomSeed: UInt64?

    var timesteps: Int = 0
    var totalTimesteps: Int = 0
    var updates: Int = 0
    var progressRemaining: Double = 1.0

    var shouldContinue: Bool = true
    private(set) var isSessionRunning = false
    var callbackRunner: CallbackRunner?
    var key: MLXArray
    private var batchGenerator: SeededGenerator
    private var compiledTrainStep: TrainStep?

    /// The compiled parts of one minibatch update.
    private struct TrainStep {
        /// Returns the metrics of a minibatch. Without ``update`` it also updates the policy, and
        /// with it the gradients follow the metrics.
        let run: ([MLXArray]) -> [MLXArray]
        /// Updates the policy with the gradients, or `nil` without a KL limit. With a limit, the KL
        /// has to be known before the update.
        let update: (([MLXArray]) -> [MLXArray])?
    }
    /// The number of values `PPOMath.losses` returns.
    private static let metricCount = 6
    private static let approxKLIndex = 4
    private var compiledSampleStep: (([MLXArray]) -> [MLXArray])?

    /// Creates a PPO agent bound to an environment.
    ///
    /// - Parameters:
    ///   - env: The environment to train in.
    ///   - learningRate: Learning-rate schedule. Defaults to 3e-4.
    ///   - policyConfig: Network architecture and initialization options.
    ///   - config: PPO hyper-parameters.
    ///   - seed: Optional PRNG seed for reproducibility.
    public init(
        env: sending any Env,
        learningRate: any LearningRateSchedule = ConstantLearningRate(3e-4),
        policyConfig: PPOPolicyConfig = PPOPolicyConfig(),
        config: PPOConfig = PPOConfig(),
        seed: UInt64? = nil
    ) throws {
        try self.init(
            observationSpace: env.observationSpace,
            actionSpace: env.actionSpace,
            env: env,
            learningRate: learningRate,
            policyConfig: policyConfig,
            config: config,
            seed: seed
        )
    }

    /// Creates a PPO agent with explicit spaces, optionally attaching an environment.
    ///
    /// Use this init to restore a saved agent without an environment, then attach one later
    /// via ``setEnv(_:)`` before calling ``learn(totalTimesteps:callbacks:resetProgress:)``.
    ///
    /// - Parameters:
    ///   - observationSpace: The environment observation space.
    ///   - actionSpace: The environment action space.
    ///   - env: Optional environment. Defaults to `nil`.
    ///   - learningRate: Learning-rate schedule. Defaults to 3e-4.
    ///   - policyConfig: Network architecture and initialization options.
    ///   - config: PPO hyper-parameters.
    ///   - seed: Optional PRNG seed for reproducibility.
    public init(
        observationSpace: any Space,
        actionSpace: any Space,
        env: (any Env)? = nil,
        learningRate: any LearningRateSchedule = ConstantLearningRate(3e-4),
        policyConfig: PPOPolicyConfig = PPOPolicyConfig(),
        config: PPOConfig = PPOConfig(),
        seed: UInt64? = nil
    ) throws {
        try requireTrainableObservations(observationSpace)
        try requireActionsFromZero(actionSpace)
        if config.useSDE && boxSpace(from: actionSpace) == nil {
            throw GymnazoError.invalidConfiguration("PPO useSDE requires a Box action space.")
        }
        try config.validate()

        self.env = env
        self.config = config
        self.policyConfig = policyConfig
        self.policy = try PPOPolicy(
            observationSpace: observationSpace,
            actionSpace: actionSpace,
            config: policyConfig,
            useSDE: config.useSDE,
            initializationKey: seed.map(MLX.key)
        )
        self.learningRate = learningRate
        self.randomSeed = seed
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
        self.batchGenerator = SeededGenerator(
            seed: (seed ?? UInt64.random(in: 0..<UInt64.max)) ^ 0xA24B_AED4_963E_E407)

        let optimizerConfig: OptimizerConfig = .adam()
        self.optimizer = optimizerConfig.makeScheduled(
            learningRate: Float(learningRate.value(at: 1.0)), schedule: learningRate
        )
    }

    init(
        policy: sending PPOPolicy,
        optimizer: sending Adam,
        config: PPOConfig,
        policyConfig: PPOPolicyConfig,
        learningRate: any LearningRateSchedule,
        seed: UInt64?,
        timesteps: Int,
        totalTimesteps: Int,
        progressRemaining: Double,
        updates: Int,
        env: sending (any Env)? = nil
    ) {
        self.env = env
        self.policy = policy
        self.optimizer = optimizer
        self.config = config
        self.policyConfig = policyConfig
        self.learningRate = learningRate
        self.randomSeed = seed
        self.timesteps = timesteps
        self.totalTimesteps = totalTimesteps
        self.progressRemaining = progressRemaining
        self.updates = updates
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
        self.batchGenerator = SeededGenerator(
            seed: (seed ?? UInt64.random(in: 0..<UInt64.max)) ^ 0xA24B_AED4_963E_E407)
    }

    /// Runs the PPO training loop for the specified number of environment steps.
    ///
    /// - Parameters:
    ///   - totalTimesteps: Total environment steps to collect.
    ///   - callbacks: Optional callbacks for step, episode, train, and snapshot events.
    ///   - resetProgress: If `true` (default), resets the timestep counter, update counter,
    ///     and progress remaining before training.
    public func learn(
        totalTimesteps: Int,
        callbacks: LearnCallbacks?,
        resetProgress: Bool = true
    ) async throws {
        try beginSession()
        defer { endSession() }
        self.totalTimesteps = totalTimesteps
        if resetProgress {
            self.timesteps = 0
            self.updates = 0
            self.progressRemaining = 1.0
        }
        shouldContinue = true

        guard var environment = env else {
            throw GymnazoError.invalidState("PPO.learn requires an environment.")
        }

        var rolloutBuffer = try RolloutBuffer(
            bufferSize: config.nSteps,
            observationSpace: policy.observationSpace,
            actionSpace: policy.actionSpace,
            numEnvs: 1
        )

        let start = try environment.reset(
            seed: environmentSeed(randomSeed, timesteps: timesteps), options: nil)
        var lastObs = start.obs
        var lastMask = try actionMask(in: start.info)
        try requireObservation(lastObs, in: policy.observationSpace)
        var lastEpisodeStart: Float = 1.0
        var episodeReward: Double = 0.0
        var episodeLength: Int = 0

        while timesteps < self.totalTimesteps {
            try Task.checkCancellation()
            guard shouldContinue else { break }
            rolloutBuffer.reset()

            let rolloutSteps = min(config.nSteps, self.totalTimesteps - timesteps)
            if rolloutSteps <= 0 { break }

            if config.useSDE && config.sdeSampleFreq <= 0 {
                let (noiseKey, nextKey) = MLX.split(key: key)
                key = nextKey
                policy.resetNoise(nEnvs: 1, key: noiseKey)
            }

            for stepIndex in 0..<rolloutSteps {
                try Task.checkCancellation()
                await runWaitingCalls()
                guard shouldContinue else { break }

                if config.useSDE && config.sdeSampleFreq > 0
                    && stepIndex % config.sdeSampleFreq == 0
                {
                    let (noiseKey, nextKey) = MLX.split(key: key)
                    key = nextKey
                    policy.resetNoise(nEnvs: 1, key: noiseKey)
                }

                policy.ensureTrainingMode(false)
                let (actionKey, nextKey) = MLX.split(key: key)
                key = nextKey
                let output = sampleActions(
                    obs: lastObs, actionMasks: [lastMask], key: actionKey)

                let envAction = actionForEnvironment(output.actions)
                try MLXEval.evaluate(envAction, output.actions, output.values, output.logProb)
                let step = try environment.step(envAction)

                var terminalValue: Float = 0
                if PPOMath.shouldBootstrap(terminated: step.terminated, truncated: step.truncated) {
                    let finalObservation =
                        step.info[EnvInfoKey.finalObservation]?.cast(MLXArray.self) ?? step.obs
                    try requireObservation(finalObservation, in: policy.observationSpace)
                    let bootstrapValue = policy.predictValues(obs: finalObservation)
                    terminalValue = Self.flatten(bootstrapValue).singletonValue(Float.self)
                }
                let adjustedReward = PPOMath.reward(
                    Float(step.reward),
                    terminated: step.terminated,
                    truncated: step.truncated,
                    gamma: config.gamma,
                    terminalValue: terminalValue
                )

                rolloutBuffer.append(
                    observation: lastObs, output: output,
                    rewards: [adjustedReward], episodeStarts: [lastEpisodeStart],
                    actionMasks: [lastMask])
                lastMask = try actionMask(in: step.info, terminated: step.terminated)

                episodeReward += Double(step.reward)
                episodeLength += 1

                let done = step.terminated || step.truncated
                if done {
                    await callbacks?.onEpisodeEnd?(episodeReward, episodeLength)
                    callbackRunner?.episodeEnded(reward: episodeReward, length: episodeLength)
                    episodeReward = 0.0
                    episodeLength = 0
                    let reset = try environment.reset()
                    lastObs = try requireObservation(reset.obs, in: policy.observationSpace)
                    lastMask = try actionMask(in: reset.info)
                    lastEpisodeStart = 1.0
                } else {
                    lastObs = try requireObservation(step.obs, in: policy.observationSpace)
                    lastEpisodeStart = 0.0
                }

                timesteps += 1
                progressRemaining = 1.0 - Double(timesteps) / Double(self.totalTimesteps)

                if let onStep = callbacks?.onStep {
                    let shouldKeepRunning = await onStep(timesteps, self.totalTimesteps, 0.0)
                    if !shouldKeepRunning {
                        shouldContinue = false
                        break
                    }
                }

                if callbackRunner?.step(timesteps: timesteps) == false {
                    shouldContinue = false
                    break
                }

                if let onSnapshot = callbacks?.onSnapshot {
                    if let output = try? environment.render() {
                        if case .other(let snapshot) = output {
                            await onSnapshot(snapshot)
                        }
                    }
                }
            }

            guard shouldContinue else { break }
            guard rolloutBuffer.count > 0 else { break }

            let lastValues = policy.predictValues(obs: lastObs)
            rolloutBuffer.computeReturnsAndAdvantages(
                lastValues: lastValues,
                dones: [lastEpisodeStart],
                gamma: config.gamma,
                gaeLambda: config.gaeLambda
            )
            try await train(rolloutBuffer: rolloutBuffer, callbacks: callbacks)
        }

        self.env = environment
    }

    /// Evaluates the current policy for the given number of episodes.
    ///
    /// - Parameters:
    ///   - episodes: Number of episodes to evaluate.
    ///   - deterministic: If `true` (default), uses the mode action instead of sampling.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    @discardableResult
    public func evaluate(
        episodes: Int,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult {
        try await evaluateAttachedEnvironment(
            episodes: episodes, deterministic: deterministic, callbacks: callbacks)
    }

    /// The number of actions, or 0 when the action space isn't ``Discrete``.
    private var discreteActionCount: Int { (policy.actionSpace as? Discrete)?.n ?? 0 }

    /// The number of actions when the agent follows action masks.
    ///
    /// It is 0 without a ``Discrete`` action space, so a reported mask throws instead of having no
    /// effect.
    var maskedActionCount: Int? { config.usesActionMasks ? discreteActionCount : nil }

    /// The mask to follow, or `nil` when the environment reports none or the agent ignores masks.
    private func actionMask(in info: Info, terminated: Bool = false) throws -> [Bool]? {
        try maskedActionCount.flatMap { try info.actionMask(count: $0, terminated: terminated) }
    }

    /// Returns an action for the given observation.
    ///
    /// - Parameters:
    ///   - observation: The current environment observation.
    ///   - actionMask: Which actions are allowed, one flag per action, or `nil` for all of them.
    ///   - deterministic: If `true` (default), returns the mode action.
    /// - Returns: The selected action. Continuous actions are clipped to the action space.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space, or the mask has the wrong length or allows no action.
    public func act(
        observation: [Float],
        actionMask: [Bool]? = nil,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        let mask = try actionMask.map { try checkedActionMask($0, count: discreteActionCount) }
        let envAction = chooseAction(
            observation: try policyInput(MLXArray(observation), for: policy.observationSpace),
            actionMask: mask, deterministic: deterministic)
        if policy.actionSpace is Discrete {
            return .discrete(Int(envAction.reshaped([-1]).asArray(Int32.self)[0]))
        }
        if policy.actionSpace is MultiDiscrete {
            return .multiDiscrete(envAction.reshaped([-1]).asArray(Int32.self).map(Int.init))
        }
        if policy.actionSpace is MultiBinary {
            return .multiBinary(envAction.reshaped([-1]).asArray(Float.self).map { $0 >= 0.5 })
        }
        return .continuous(envAction.reshaped([-1]).asArray(Float.self))
    }

    /// Returns one action per observation, for a batch of typed observations.
    ///
    /// - Parameters:
    ///   - observations: The observations.
    ///   - actionMasks: One action mask per observation, or `nil` when every action is allowed. A
    ///     mask in the list can be `nil` too.
    ///   - deterministic: If `true` (default), returns the mode actions.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observations or masks don't fit the agent.
    public func act(
        observations: [TensorValue<Float>],
        actionMasks: [[Bool]?]? = nil,
        deterministic: Bool = true
    ) throws -> [PolicyAction] {
        let masks = try actionMasks?.map { mask in
            try mask.map { try checkedActionMask($0, count: discreteActionCount) }
        }
        guard masks == nil || masks?.count == observations.count else {
            throw GymnazoError.invalidState("PPO needs one action mask for each observation.")
        }
        guard !observations.isEmpty else { return [] }
        let batch = try policyInput(observations, for: policy.observationSpace)
        policy.ensureTrainingMode(false)
        let raw = policy.forward(
            obs: batch,
            actionMasks: masks.flatMap { actionMaskRows($0, count: discreteActionCount) },
            deterministic: deterministic,
            key: deterministic ? nil : nextKey(for: &key)
        ).actions
        let actions = environmentActions(raw, count: observations.count)
        eval(actions)
        return try policyActions(actions, count: observations.count)
    }

    /// Samples actions for training, with their values and log probabilities.
    ///
    /// `actionMasks` has one mask per environment, or `nil` where every action is allowed.
    func sampleActions(
        obs: MLXArray, actionMasks: [[Bool]?], key: MLXArray
    ) -> ActorCriticOutput {
        // With gSDE the noise matrix lives outside the policy's parameters.
        guard !config.useSDE else { return policy.forward(obs: obs, key: key) }
        let masks = actionMaskRows(actionMasks, count: discreteActionCount)
        let output = buildSampleStep()([obs, key] + (masks.map { [$0] } ?? []))
        return ActorCriticOutput(actions: output[0], values: output[1], logProb: output[2])
    }

    private func buildSampleStep() -> ([MLXArray]) -> [MLXArray] {
        if let step = compiledSampleStep {
            return step
        }

        let p = policy
        let step = compile(inputs: [p]) { (args: [MLXArray]) -> [MLXArray] in
            let output = p.sample(
                obs: args[0], actionMasks: args.count > 2 ? args[2] : nil, key: args[1])
            return [output.actions, output.values, output.logProb]
        }
        compiledSampleStep = step
        return step
    }

    /// Converts a batch of policy output to the actions that environments take.
    ///
    /// The result is not evaluated, so callers can evaluate it together with the values and log
    /// probabilities.
    func environmentActions(_ raw: MLXArray, count: Int) -> MLXArray {
        if let box = boxSpace(from: policy.actionSpace) {
            var actions = raw.asType(.float32)
            if policy.squashOutput {
                actions = (try? policy.unscaleAction(actions)) ?? actions
            }
            return MLX.clip(actions, min: box.low, max: box.high)
        }
        if let multiDiscrete = policy.actionSpace as? MultiDiscrete {
            let dimension = multiDiscrete.nvec.size
            let high = multiDiscrete.nvec.asType(.int32).reshaped([1, dimension]) - 1
            let low = MLX.zeros(high.shape, dtype: .int32)
            return MLX.clip(
                raw.asType(.int32).reshaped([count, dimension]),
                min: low,
                max: high
            )
        }
        if policy.actionSpace is MultiBinary {
            return raw.asType(.float32) .>= 0.5
        }
        return raw
    }

    /// Reads evaluated actions from ``environmentActions(_:count:)``.
    func policyActions(_ actions: MLXArray, count: Int) throws -> [PolicyAction] {
        if boxSpace(from: policy.actionSpace) != nil {
            return try Self.continuousActions(actions.asArray(Float.self), count: count)
        }
        if policy.actionSpace is Discrete {
            // Sampling returns unsigned integers, and another type would need another evaluation.
            let values = actions.asArray(UInt32.self)
            guard values.count == count else {
                throw GymnazoError.invalidState("PPO returned an invalid discrete action batch.")
            }
            return values.map { .discrete(Int($0)) }
        }
        if let multiDiscrete = policy.actionSpace as? MultiDiscrete {
            let dimension = multiDiscrete.nvec.size
            let values = actions.asArray(Int32.self)
            return (0..<count).map { index in
                let start = index * dimension
                return .multiDiscrete(
                    values[start..<(start + dimension)].map(Int.init)
                )
            }
        }
        if let multiBinary = policy.actionSpace as? MultiBinary,
            let shape = multiBinary.shape
        {
            let dimension = try TensorValue<Bool>.elementCount(for: shape)
            let values = actions.asArray(Bool.self)
            return (0..<count).map { index in
                let start = index * dimension
                return .multiBinary(Array(values[start..<(start + dimension)]))
            }
        }
        throw GymnazoError.unsupportedSpaceOperation(
            operation: "batched PPO action decoding",
            spaceType: String(describing: type(of: policy.actionSpace))
        )
    }

    private static func continuousActions(
        _ values: [Float],
        count: Int
    ) throws -> [PolicyAction] {
        guard values.count.isMultiple(of: count) else {
            throw GymnazoError.invalidState("PPO returned an invalid continuous action batch.")
        }
        let dimension = values.count / count
        return (0..<count).map { index in
            let start = index * dimension
            return .continuous(Array(values[start..<(start + dimension)]))
        }
    }

    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray {
        chooseAction(observation: observation, actionMask: nil, deterministic: deterministic)
    }

    func inferenceAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) -> MLXArray {
        chooseAction(
            observation: observation, actionMask: maskedActionCount == nil ? nil : actionMask,
            deterministic: deterministic)
    }

    private func chooseAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) -> MLXArray {
        policy.ensureTrainingMode(false)
        let action = policy.forward(
            obs: observation,
            actionMasks: actionMaskRows([actionMask], count: discreteActionCount),
            deterministic: deterministic,
            key: deterministic ? nil : nextKey(for: &key)
        ).actions
        let envAction = actionForEnvironment(action)
        eval(envAction)
        return envAction
    }

    /// Stops training or evaluation shortly after the current step.
    public func stop() {
        shouldContinue = false
    }

    /// The number of timesteps taken so far.
    public var numTimesteps: Int { timesteps }
    /// The number of gradient updates so far.
    public var nUpdates: Int { updates }

    func policyParameterValues() -> [Float] {
        let arrays = policy.parameters().flattened().sorted { $0.0 < $1.0 }.map(\.1)
        eval(arrays)
        return arrays.flatMap { $0.asArray(Float.self) }
    }

    /// Attaches an environment to the agent.
    ///
    /// - Parameter environment: The environment to attach.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    public func setEnv(_ environment: sending any Env) throws {
        guard !isSessionRunning else {
            throw GymnazoError.invalidState(
                "Cannot replace an environment during training or evaluation.")
        }
        try checkSpaces(of: environment)
        env = environment
    }

    func checkSpaces(of environment: any Env) throws {
        try requireMatchingSpaces(
            of: environment, observationSpace: policy.observationSpace,
            actionSpace: policy.actionSpace)
    }

    func restore(
        timesteps: Int,
        totalTimesteps: Int,
        progressRemaining: Double,
        updates: Int
    ) {
        self.timesteps = timesteps
        self.totalTimesteps = totalTimesteps
        self.progressRemaining = progressRemaining
        self.updates = updates
    }

    func train(
        rolloutBuffer: RolloutBuffer,
        callbacks: LearnCallbacks?
    ) async throws {
        guard rolloutBuffer.count > 0 else { return }

        await callbacks?.onPhase?(compiledTrainStep == nil ? .compiling : .updating)
        callbackRunner?.collectionEnded()
        policy.setTrainingMode(true)
        defer { policy.setTrainingMode(false) }
        let lr = Float(learningRate.value(at: progressRemaining))
        optimizer.learningRate = lr
        let step = buildTrainStep()

        guard let rollout = rolloutBuffer.prepared() else { return }
        var metricRows: [MLXArray] = []
        var continueTraining = true
        for _ in 0..<config.nEpochs {
            for batch in rollout.batches(batchSize: config.batchSize, generator: &batchGenerator) {
                let outputs = step.run(
                    [
                        batch.observations, batch.actions, batch.values,
                        batch.logProbs, batch.advantages, batch.returns,
                    ] + (batch.actionMasks.map { [$0] } ?? [])
                )
                let metrics = MLX.stacked(Array(outputs.prefix(Self.metricCount)))
                metricRows.append(metrics)

                if let targetKL = config.targetKL, let update = step.update {
                    try checkedEval(metrics, outputs)
                    let approxKL = outputs[Self.approxKLIndex].scalarValue(Float.self)
                    if PPOMath.shouldStop(approxKL: approxKL, targetKL: targetKL) {
                        continueTraining = false
                        break
                    }
                    _ = update(Array(outputs.dropFirst(Self.metricCount)))
                }
                try checkedEval(metrics, policy, optimizer)
                await runWaitingCalls()
                // Choosing an action turns training mode off.
                policy.ensureTrainingMode(true)
            }
            updates += 1
            if !continueTraining { break }
        }
        await callbacks?.onPhase?(.collecting)
        callbackRunner?.collectionStarted()
        guard callbacks?.onTrain != nil || callbackRunner?.recordsMetrics == true else {
            return
        }
        let means = MLX.mean(MLX.stacked(metricRows), axis: 0).asArray(Float.self)

        let bufferStats = (
            values: rollout.batch.values.asArray(Float.self),
            returns: rollout.batch.returns.asArray(Float.self)
        )
        let explainedVariance = Self.explainedVariance(
            values: bufferStats.values,
            returns: bufferStats.returns
        )

        let metrics: [String: Double] = [
            LogKey.Train.loss: Double(means[0]),
            LogKey.Train.policyLoss: Double(means[1]),
            LogKey.Train.valueLoss: Double(means[2]),
            LogKey.Train.entropyLoss: Double(means[3]),
            "train/ent_coef": config.entCoef,
            LogKey.Train.learningRate: Double(lr),
            LogKey.Train.approxKL: Double(means[4]),
            LogKey.Train.clipFraction: Double(means[5]),
            LogKey.Train.nUpdates: Double(updates),
            "train/explained_variance": explainedVariance,
        ]

        await callbacks?.onTrain?(metrics)
        callbackRunner?.trained(metrics)
    }

    private func buildTrainStep() -> TrainStep {
        if let step = compiledTrainStep {
            return step
        }

        let p = policy
        let opt = optimizer
        let clipRange = Float(config.clipRange)
        let clipRangeVf = config.clipRangeVf.map(Float.init)
        let entCoef = Float(config.entCoef)
        let vfCoef = Float(config.vfCoef)
        let maxGradNorm = Float(config.maxGradNorm)
        let normalizeAdvantage = config.normalizeAdvantage

        let vg = valueAndGrad(model: p) {
            (model: PPOPolicy, args: [MLXArray]) -> [MLXArray] in
            let observations = args[0]
            let actions = args[1]
            let oldValues = args[2]
            let oldLogProbs = args[3]
            let advantages =
                normalizeAdvantage && args[4].size > 1
                ? Self.normalizeAdvantages(args[4]) : args[4]
            let returns = args[5]

            let (valuesRaw, logProbRaw, entropyRaw) = model.evaluateActions(
                obs: observations,
                actions: actions,
                actionMasks: args.count > 6 ? args[6] : nil
            )
            let values = Self.flatten(valuesRaw)
            let logProb = Self.flatten(logProbRaw)
            let losses = PPOMath.losses(
                values: values,
                logProb: logProb,
                entropy: entropyRaw.map(Self.flatten),
                oldValues: oldValues,
                oldLogProbs: oldLogProbs,
                advantages: advantages,
                returns: returns,
                clipRange: clipRange,
                clipRangeVf: clipRangeVf,
                entCoef: entCoef,
                vfCoef: vfCoef
            )
            return [losses[0]] + losses.dropFirst().map { MLX.stopGradient($0) }
        }

        let clippedGradients: ([MLXArray]) -> ([MLXArray], ModuleParameters) = { args in
            let (values, gradients) = vg(p, args)
            guard maxGradNorm > 0.0 else { return (values, gradients) }
            return (values, Self.clipGradients(gradients, maxNorm: maxGradNorm))
        }

        let step: TrainStep
        if config.targetKL == nil {
            let run: ([MLXArray]) -> [MLXArray] = { args in
                let (values, gradients) = clippedGradients(args)
                opt.update(model: p, gradients: gradients)
                return values
            }
            step = TrainStep(
                run: compile(inputs: [p, opt], outputs: [p, opt], run), update: nil)
        } else {
            let gradientKeys = p.trainableParameters().flattened().map(\.0).sorted()
            let run: ([MLXArray]) -> [MLXArray] = { args in
                let (values, gradients) = clippedGradients(args)
                let gradientsByKey = Dictionary(uniqueKeysWithValues: gradients.flattened())
                return values + gradientKeys.map { gradientsByKey[$0]! }
            }
            let update: ([MLXArray]) -> [MLXArray] = { args in
                let gradients = Dictionary(uniqueKeysWithValues: zip(gradientKeys, args))
                opt.update(model: p, gradients: ModuleParameters.unflattened(gradients))
                return []
            }
            step = TrainStep(
                run: compile(inputs: [p], outputs: [p], run),
                update: compile(inputs: [p, opt], outputs: [p, opt], update))
        }
        compiledTrainStep = step
        return step
    }

    private func actionForEnvironment(_ action: MLXArray) -> MLXArray {
        if let box = boxSpace(from: policy.actionSpace) {
            var clipped = action.asType(.float32)
            if policy.squashOutput {
                clipped = (try? policy.unscaleAction(clipped)) ?? clipped
            }
            clipped = MLX.clip(clipped, min: box.low, max: box.high)
            if let shape = box.shape, clipped.size == shape.reduce(1, *) {
                clipped = clipped.reshaped(shape)
            }
            return clipped
        }

        if policy.actionSpace is Discrete {
            var discreteAction = action.asType(.int32)
            if discreteAction.ndim == 0 {
                discreteAction = discreteAction.reshaped([1])
            } else if discreteAction.ndim > 1 {
                discreteAction = discreteAction.reshaped([-1])
                if discreteAction.shape[0] != 1 {
                    discreteAction = discreteAction[0].reshaped([1])
                }
            }
            return discreteAction
        }

        if let multiDiscrete = policy.actionSpace as? MultiDiscrete {
            var multiAction = action.asType(.int32).reshaped([-1])
            let high = multiDiscrete.nvec.asType(.int32).reshaped([-1]) - 1
            let low = MLX.zeros(high.shape, dtype: .int32)
            multiAction = MLX.clip(multiAction, min: low, max: high)
            return multiAction
        }

        if policy.actionSpace is MultiBinary {
            let binaryAction = (action.asType(.float32) .>= 0.5).asType(.int32)
            return binaryAction.reshaped([-1])
        }

        return action
    }

    func actionValues(observation: [Float], deterministic: Bool) throws -> [Float] {
        switch try act(observation: observation, deterministic: deterministic) {
        case .discrete(let action):
            return [Float(action)]
        case .multiDiscrete(let actions):
            return actions.map(Float.init)
        case .multiBinary(let actions):
            return actions.map { $0 ? 1 : 0 }
        case .continuous(let actions):
            return actions
        }
    }

    func beginSession() throws {
        guard !isSessionRunning else {
            throw GymnazoError.invalidState("Training or evaluation is already running.")
        }
        isSessionRunning = true
    }

    func endSession() {
        isSessionRunning = false
    }

    private static func flatten(_ value: MLXArray) -> MLXArray {
        if value.ndim == 0 {
            return value.reshaped([1])
        }
        return value.reshaped([-1])
    }

    private static func normalizeAdvantages(_ advantages: MLXArray) -> MLXArray {
        let mean = MLX.mean(advantages)
        let centered = advantages - mean
        let variance = MLX.mean(centered * centered)
        let std = MLX.sqrt(variance)
        return centered / (std + 1e-8)
    }

    private static func clipGradients(_ gradients: ModuleParameters, maxNorm: Float)
        -> ModuleParameters
    {
        let flattened = Dictionary(uniqueKeysWithValues: gradients.flattened())
        var totalNormSq = MLXArray(0.0)
        for (_, gradient) in flattened.sorted(by: { $0.key < $1.key }) {
            totalNormSq = totalNormSq + MLX.sum(gradient ** 2)
        }
        let totalNorm = MLX.sqrt(totalNormSq)
        let clipCoef = MLX.minimum(maxNorm / (totalNorm + 1e-6), 1.0)
        var clipped: [String: MLXArray] = [:]
        for (key, gradient) in flattened {
            clipped[key] = gradient * clipCoef
        }
        return ModuleParameters.unflattened(clipped)
    }

    static func explainedVariance(values: [Float], returns: [Float]) -> Double {
        guard values.count == returns.count, values.count > 1 else { return 0.0 }
        let n = Double(returns.count)
        let meanReturns = returns.reduce(0.0) { $0 + Double($1) } / n
        let varianceReturns =
            returns.reduce(0.0) { partial, value in
                let centered = Double(value) - meanReturns
                return partial + centered * centered
            } / n
        if !varianceReturns.isFinite || varianceReturns < 1e-12 {
            return 0.0
        }

        let residuals = zip(returns, values).map { Double($0.0) - Double($0.1) }
        let meanResidual = residuals.reduce(0.0, +) / n
        let varianceResidual =
            residuals.reduce(0.0) { partial, residual in
                let centered = residual - meanResidual
                return partial + centered * centered
            } / n
        let explained = 1.0 - varianceResidual / varianceReturns
        if explained.isFinite {
            return explained
        }
        return 0.0
    }
}
