import Dispatch
import MLX
import MLXNN
import MLXOptimizers

/// Deep Q-Network (DQN), an off-policy algorithm for discrete action spaces.
///
/// DQN learns action values with a replay buffer and a target network, and explores
/// with an epsilon-greedy schedule.
///
/// ```swift
/// let model = try DQN(env: try await Gymnazo.make("CartPole"))
/// try await model.learn(totalTimesteps: 100_000, callbacks: nil)
/// let action = try await model.act(observation: [0, 0, 0, 0])
/// ```
///
/// When the environment reports an ``EnvInfoKey/actionMask``, the agent only chooses and learns from
/// allowed actions. Turn that off with ``DQNConfig/usesActionMasks``.
public actor DQN: QueuedAgent {
    nonisolated let queue = DispatchSerialQueue(label: "Gymnazo.DQN")
    var nextWaitingCalls = DispatchTime.now()

    /// Runs the agent on its own queue, so training never blocks Swift's shared threads.
    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    /// DQN hyperparameters.
    public nonisolated let config: DQNConfig
    /// Q-network architecture.
    public nonisolated let policyConfig: DQNPolicyConfig
    /// Optimizer settings.
    public nonisolated let optimizerConfig: DQNOptimizerConfig

    var env: (any Env)?
    private let policy: DQNPolicy
    private let targetPolicy: DQNPolicy
    var optimizer: Adam
    var buffer: ReplayBuffer?
    let learningRate: any LearningRateSchedule
    let randomSeed: UInt64?

    var explorationRate: Double
    var timesteps: Int = 0
    var totalTimesteps: Int = 0
    var gradientSteps: Int = 0
    private var stepsSinceTargetUpdate = 0
    var progressRemaining: Double = 1.0

    var shouldContinue: Bool = true
    private(set) var isSessionRunning = false
    var callbackRunner: CallbackRunner?
    var gradientRounds = GradientRounds()
    private var priorityUpdates: [PriorityUpdate] = []
    private var explorationGenerator: SeededGenerator
    private var compiledStep: (([MLXArray]) -> [MLXArray])?

    /// The errors of a gradient step, which become the priorities of its transitions.
    private struct PriorityUpdate {
        let transitions: [Int]
        let errors: MLXArray
    }

    /// Creates a DQN agent bound to an environment.
    ///
    /// - Parameters:
    ///   - env: The environment to train in. Its action space must be ``Discrete``.
    ///   - learningRate: The learning rate schedule. Defaults to 1e-4.
    ///   - policyConfig: Q-network architecture.
    ///   - config: DQN hyperparameters.
    ///   - optimizerConfig: Optimizer settings.
    ///   - seed: The PRNG seed, or `nil` for a random one.
    /// - Throws: ``GymnazoError`` when the action space is not ``Discrete``, or the observation space
    ///   can't be trained on.
    public init(
        env: sending any Env,
        learningRate: any LearningRateSchedule = ConstantLearningRate(1e-4),
        policyConfig: DQNPolicyConfig = DQNPolicyConfig(),
        config: DQNConfig = DQNConfig(),
        optimizerConfig: DQNOptimizerConfig = DQNOptimizerConfig(),
        seed: UInt64? = nil
    ) throws {
        guard let discrete = env.actionSpace as? Discrete else {
            throw GymnazoError.invalidActionType(
                expected: "Discrete",
                actual: String(describing: type(of: env.actionSpace))
            )
        }

        try requireTrainableObservations(env.observationSpace)
        try requireActionsFromZero(discrete)
        let networks = try DQNNetworks(
            observationSpace: env.observationSpace,
            nActions: discrete.n,
            config: policyConfig,
            initializationSeed: seed
        )
        try config.validate()

        self.env = env
        self.config = config
        self.policyConfig = policyConfig
        self.optimizerConfig = optimizerConfig
        self.policy = networks.qNet
        self.targetPolicy = networks.qNetTarget
        self.learningRate = learningRate
        self.explorationRate = config.explorationInitialEps
        self.randomSeed = seed
        self.explorationGenerator = Self.makeExplorationGenerator(seed: seed)

        let lr = Float(learningRate.value(at: 1.0))
        self.optimizer = optimizerConfig.optimizer.makeScheduled(
            learningRate: lr, schedule: learningRate)
    }

    /// Creates a DQN agent from spaces, with an optional environment.
    ///
    /// Attach an environment with ``setEnv(_:)`` before training if none is given.
    public init(
        observationSpace: any Space,
        actionSpace: Discrete,
        env: (any Env)? = nil,
        learningRate: any LearningRateSchedule = ConstantLearningRate(1e-4),
        policyConfig: DQNPolicyConfig = DQNPolicyConfig(),
        config: DQNConfig = DQNConfig(),
        optimizerConfig: DQNOptimizerConfig = DQNOptimizerConfig(),
        seed: UInt64? = nil
    ) throws {
        try requireTrainableObservations(observationSpace)
        try requireActionsFromZero(actionSpace)
        let networks = try DQNNetworks(
            observationSpace: observationSpace,
            nActions: actionSpace.n,
            config: policyConfig,
            initializationSeed: seed
        )
        try config.validate()

        self.env = env
        self.config = config
        self.policyConfig = policyConfig
        self.optimizerConfig = optimizerConfig
        self.policy = networks.qNet
        self.targetPolicy = networks.qNetTarget
        self.learningRate = learningRate
        self.explorationRate = config.explorationInitialEps
        self.randomSeed = seed
        self.explorationGenerator = Self.makeExplorationGenerator(seed: seed)

        let lr = Float(learningRate.value(at: 1.0))
        self.optimizer = optimizerConfig.optimizer.makeScheduled(
            learningRate: lr, schedule: learningRate)
    }

    init(
        networks: sending DQNNetworks,
        optimizer: sending Adam,
        config: DQNConfig,
        policyConfig: DQNPolicyConfig,
        optimizerConfig: DQNOptimizerConfig,
        learningRate: any LearningRateSchedule,
        seed: UInt64?,
        timesteps: Int,
        totalTimesteps: Int,
        progressRemaining: Double,
        explorationRate: Double,
        gradientSteps: Int,
        buffer: sending ReplayBuffer?,
        env: sending (any Env)? = nil
    ) {
        self.env = env
        self.policy = networks.qNet
        self.targetPolicy = networks.qNetTarget
        self.optimizer = optimizer
        self.config = config
        self.policyConfig = policyConfig
        self.optimizerConfig = optimizerConfig
        self.learningRate = learningRate
        self.randomSeed = seed
        self.timesteps = timesteps
        self.totalTimesteps = totalTimesteps
        self.progressRemaining = progressRemaining
        self.explorationRate = explorationRate
        self.gradientSteps = gradientSteps
        self.stepsSinceTargetUpdate = timesteps % config.targetUpdateInterval
        self.buffer = buffer
        self.explorationGenerator = Self.makeExplorationGenerator(seed: seed)
    }

    /// Trains the agent for `totalTimesteps` environment steps.
    ///
    /// - Parameters:
    ///   - totalTimesteps: The number of steps to take.
    ///   - callbacks: Callbacks for steps, episodes, updates and snapshots.
    ///   - resetProgress: Whether to reset the timestep counter first.
    /// - Throws: ``GymnazoError`` when no environment is attached or training is already running.
    public func learn(
        totalTimesteps: Int,
        callbacks: LearnCallbacks?,
        resetProgress: Bool = true
    ) async throws {
        try beginSession()
        defer { endSession() }
        self.totalTimesteps = totalTimesteps
        if resetProgress { self.timesteps = 0 }
        shouldContinue = true

        try setupBuffer()
        if let info = buffer?.allocationInfo, info.wasCapped {
            await callbacks?.onBufferAllocated?(info)
        }

        guard var environment = env else {
            throw GymnazoError.invalidState("DQN.learn requires an environment.")
        }

        let start = try environment.reset(
            seed: environmentSeed(randomSeed, timesteps: timesteps), options: nil)
        var lastObs = try requireObservation(start.obs, in: policy.observationSpace)
        var actionMask = try self.actionMask(in: start.info)
        var collectedSteps = 0
        var collectedEpisodes = 0
        var stepsSinceTrain = 0
        var episodeReward: Double = 0
        var episodeLength: Int = 0

        while timesteps < self.totalTimesteps {
            try Task.checkCancellation()
            await runWaitingCalls()
            guard shouldContinue else { break }

            updateExplorationRate()

            let action = inferenceAction(
                observation: lastObs, actionMask: actionMask, deterministic: false)
            let step = try environment.step(action)
            let reward = Float(step.reward)
            let terminated = step.terminated
            let truncated = step.truncated

            episodeReward += Double(reward)
            episodeLength += 1

            let bufferNextObs =
                step.info[EnvInfoKey.finalObservation]?.cast(MLXArray.self)
                ?? step.obs
            let nextActionMask = try maskedActionCount.flatMap {
                try step.nextActionMask(count: $0)
            }

            try buffer?.add(
                obs: lastObs,
                action: action,
                reward: MLXArray(reward),
                nextObs: bufferNextObs,
                terminated: terminated,
                truncated: truncated,
                nextActionMask: nextActionMask
            )

            try MLXEval.evaluate(action, bufferNextObs)

            if terminated || truncated {
                await callbacks?.onEpisodeEnd?(episodeReward, episodeLength)
                callbackRunner?.episodeEnded(reward: episodeReward, length: episodeLength)
                episodeReward = 0
                episodeLength = 0
                let reset = try environment.reset()
                lastObs = try requireObservation(reset.obs, in: policy.observationSpace)
                actionMask = try self.actionMask(in: reset.info)
                collectedEpisodes += 1
            } else {
                lastObs = try requireObservation(step.obs, in: policy.observationSpace)
                actionMask = nextActionMask
            }

            timesteps += 1
            collectedSteps += 1
            try collectedTransitions(1)
            if timesteps >= config.learningStarts { stepsSinceTrain += 1 }
            progressRemaining = 1.0 - Double(timesteps) / Double(self.totalTimesteps)

            if let onStep = callbacks?.onStep {
                let cont = await onStep(timesteps, self.totalTimesteps, explorationRate)
                if !cont { break }
            }

            if callbackRunner?.step(timesteps: timesteps) == false { break }

            if let onSnapshot = callbacks?.onSnapshot {
                if let output = try? environment.render() {
                    if case .other(let snapshot) = output {
                        await onSnapshot(snapshot)
                    }
                }
            }

            let shouldTrain: Bool
            switch config.trainFrequency.unit {
            case .step:
                shouldTrain = collectedSteps % config.trainFrequency.frequency == 0
            case .episode:
                shouldTrain =
                    (terminated || truncated)
                    && collectedEpisodes % config.trainFrequency.frequency == 0
            }

            if shouldTrain && timesteps >= config.learningStarts {
                let gradSteps: Int
                switch config.gradientSteps {
                case .fixed(let steps): gradSteps = steps
                case .asCollectedSteps: gradSteps = stepsSinceTrain
                }
                let didTrain = try await train(
                    gradientSteps: gradSteps, batchSize: config.batchSize, callbacks: callbacks)
                if didTrain { stepsSinceTrain = 0 }
            }
        }

        self.env = environment
        try await finishGradientRounds(callbacks: callbacks)
    }

    /// Evaluates the current policy for the given number of episodes.
    ///
    /// - Parameters:
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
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

    /// Returns the action for an observation.
    ///
    /// - Parameters:
    ///   - observation: The observation.
    ///   - actionMask: Which actions are allowed, one flag per action, or `nil` for all of them.
    ///   - deterministic: Whether to return the best known action instead of exploring.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space, or the mask has the wrong length or allows no action.
    public func act(
        observation: [Float],
        actionMask: [Bool]? = nil,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        let action = inferenceAction(
            observation: try policyInput(MLXArray(observation), for: policy.observationSpace),
            actionMask: try checked(actionMask), deterministic: deterministic)
        return .discrete(Int(action.reshaped([-1]).asArray(Int32.self)[0]))
    }

    /// Returns one action per observation, for a batch of typed observations.
    ///
    /// - Parameters:
    ///   - observations: The observations.
    ///   - actionMasks: The mask of each observation, or `nil` to allow every action.
    ///   - deterministic: Whether to return the best known actions instead of exploring.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observations or masks can't be used.
    public func act(
        observations: [TensorValue<Float>],
        actionMasks: [[Bool]?]? = nil,
        deterministic: Bool = true
    ) throws -> [PolicyAction] {
        let masks = try (actionMasks ?? Array(repeating: nil, count: observations.count))
            .map(checked)
        guard masks.count == observations.count else {
            throw GymnazoError.invalidState(
                "Expected \(observations.count) action masks, got \(masks.count).")
        }
        guard !observations.isEmpty else { return [] }
        return try batchActions(
            obs: policyInput(observations, for: policy.observationSpace), actionMasks: masks,
            deterministic: deterministic)
    }

    /// Chooses one action for each row of `obs`, with one mask per row.
    func batchActions(
        obs: MLXArray, actionMasks: [[Bool]?], deterministic: Bool
    ) throws -> [PolicyAction] {
        let greedy = selectAction(
            obs: obs, actionMasks: actionMaskRows(actionMasks, count: policy.nActions)
        ).asArray(Int32.self)
        guard greedy.count == actionMasks.count else {
            throw GymnazoError.invalidState("DQN returned an invalid action batch.")
        }
        return zip(greedy, actionMasks).map { action, mask in
            let explored = deterministic ? nil : exploratoryAction(actionMask: mask)
            return .discrete(Int(explored ?? action))
        }
    }

    var maskedActionCount: Int? { config.usesActionMasks ? policy.nActions : nil }

    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray {
        inferenceAction(observation: observation, actionMask: nil, deterministic: deterministic)
    }

    func inferenceAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) -> MLXArray {
        if !deterministic, let action = exploratoryAction(actionMask: actionMask) {
            return MLXArray([action])
        }
        return selectAction(obs: observation, actionMasks: actionMask.map { MLXArray($0) })
    }

    func checked(_ actionMask: [Bool]?) throws -> [Bool]? {
        try actionMask.map { try checkedActionMask($0, count: policy.nActions) }
    }

    /// The mask to follow, or `nil` when the environment reports none or the agent ignores masks.
    private func actionMask(in info: Info) throws -> [Bool]? {
        try maskedActionCount.flatMap { try info.actionMask(count: $0) }
    }

    /// Stops training or evaluation shortly after the current step.
    public func stop() {
        shouldContinue = false
    }

    /// The number of timesteps taken so far.
    public var numTimesteps: Int { timesteps }
    /// The current exploration rate.
    public var epsilon: Double { explorationRate }
    var qNet: DQNPolicy { policy }
    var qNetTarget: DQNPolicy { targetPolicy }

    func policyParameterValues() -> [Float] {
        let arrays = policy.parameters().flattened().sorted { $0.0 < $1.0 }.map(\.1)
        eval(arrays)
        return arrays.flatMap { $0.asArray(Float.self) }
    }

    /// Attaches the environment used for training and evaluation.
    ///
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
        explorationRate: Double,
        gradientSteps: Int
    ) {
        self.timesteps = timesteps
        self.totalTimesteps = totalTimesteps
        self.progressRemaining = progressRemaining
        self.explorationRate = explorationRate
        self.gradientSteps = gradientSteps
        self.stepsSinceTargetUpdate = timesteps % config.targetUpdateInterval
    }

    /// Creates the replay buffer if there is none, and starts a run in it.
    func setupBuffer(numEnvs: Int = 1) throws {
        defer {
            buffer?.beginRun(numEnvs: numEnvs)
            buffer?.prioritize(config.prioritizedReplay)
        }
        guard buffer == nil else { return }
        let bufferConfig = ReplayBuffer.Configuration(
            bufferSize: config.bufferSize,
            optimizeMemoryUsage: config.optimizeMemoryUsage,
            handleTimeoutTermination: config.handleTimeoutTermination,
            frameStack: config.replayFrameStack,
            seed: randomSeed
        )
        buffer = try ReplayBuffer(
            observationSpace: policy.observationSpace,
            actionSpace: policy.actionSpace,
            config: bufferConfig,
            numEnvs: numEnvs
        )
    }

    func beginSession() throws {
        guard !isSessionRunning else {
            throw GymnazoError.invalidState("Training or evaluation is already running.")
        }
        isSessionRunning = true
        gradientRounds = GradientRounds()
        priorityUpdates = []
    }

    func endSession() {
        isSessionRunning = false
    }

    func updateExplorationRate() {
        explorationRate = DQNMath.explorationRate(
            initial: config.explorationInitialEps,
            final: config.explorationFinalEps,
            timestep: timesteps,
            totalTimesteps: totalTimesteps,
            fraction: config.explorationFraction
        )
    }

    private static func makeExplorationGenerator(seed: UInt64?) -> SeededGenerator {
        // The replay buffer uses the plain seed, so this keeps the two sequences apart.
        SeededGenerator(
            seed: (seed ?? UInt64.random(in: 0...UInt64.max)) ^ 0x5851_F42D_4C95_7F2D)
    }

    /// Returns a random action with probability ``epsilon``, or `nil` to take the greedy one.
    ///
    /// Every step reads this draw at once, and reading a value from MLX costs an evaluation.
    private func exploratoryAction(actionMask: [Bool]?) -> Int32? {
        guard Double.random(in: 0..<1, using: &explorationGenerator) < explorationRate else {
            return nil
        }
        if let actionMask {
            return actionMask.indices.filter { actionMask[$0] }
                .randomElement(using: &explorationGenerator).map(Int32.init)
        }
        return Int32.random(in: 0..<Int32(policy.nActions), using: &explorationGenerator)
    }

    private func selectAction(obs: MLXArray, actionMasks: MLXArray?) -> MLXArray {
        policy.ensureTrainingMode(false)
        let qValues = DQNMath.allowedValues(
            policy(obs: obs), actionMasks: actionMasks, stream: .cpu)
        var action = MLX.argMax(qValues, axis: -1, stream: .cpu).asType(.int32, stream: .cpu)
        if action.ndim == 0 { action = action.reshaped([1]) }
        eval(action)
        return action
    }

    func trainValues(gradientSteps: Int, batchSize: Int, callbacks: LearnCallbacks?) async throws
        -> Bool
    {
        try await train(gradientSteps: gradientSteps, batchSize: batchSize, callbacks: callbacks)
    }

    @discardableResult
    private func train(
        gradientSteps: Int,
        batchSize: Int,
        callbacks: LearnCallbacks?
    ) async throws -> Bool {
        guard let count = buffer?.count, count >= batchSize else { return false }

        await callbacks?.onPhase?(compiledStep == nil ? .compiling : .updating)
        callbackRunner?.collectionEnded()
        let lr = Float(learningRate.value(at: progressRemaining))
        optimizer.learningRate = lr

        let step = buildCompiledStep()
        let beta =
            config.prioritizedReplay?.beta(progressRemaining: progressRemaining) ?? 1

        var lossArrays: [MLXArray] = []
        var tdArrays: [MLXArray] = []
        var qArrays: [MLXArray] = []
        lossArrays.reserveCapacity(gradientSteps)
        tdArrays.reserveCapacity(gradientSteps)
        qArrays.reserveCapacity(gradientSteps)

        for _ in 0..<gradientSteps {
            try Task.checkCancellation()
            // Sampling from a copy of the buffer would copy all of its priorities.
            guard
                let batch = try buffer?.sample(
                    batchSize, steps: config.nSteps, gamma: Float(config.gamma), beta: beta)
            else { break }

            var inputs = [batch.obs, batch.actions, batch.nextObs, batch.rewards, batch.dones]
            if let discounts = batch.discounts { inputs.append(discounts) }
            if let weights = batch.weights { inputs.append(weights) }
            if config.usesActionMasks, let masks = batch.nextActionMasks { inputs.append(masks) }
            let values = step(inputs)
            try gradientRounds.start([values, policy, optimizer], loss: values[0])
            if config.prioritizedReplay != nil {
                priorityUpdates.append(
                    PriorityUpdate(transitions: batch.transitions, errors: values[3]))
                applyPriorityUpdates(keeping: GradientRounds.maxRunningSteps)
            }

            lossArrays.append(values[0])
            tdArrays.append(values[1])
            qArrays.append(values[2])

            self.gradientSteps += 1
        }

        await callbacks?.onPhase?(.collecting)
        callbackRunner?.collectionStarted()
        guard callbacks?.onTrain != nil || callbackRunner?.recordsMetrics == true else {
            return true
        }
        let previousRound = gradientRounds.exchangeMetrics {
            var metrics = ["learningRate": Double(lr)]
            metrics["loss"] = scalarMean(lossArrays)
            metrics["tdError"] = scalarMean(tdArrays)
            metrics["meanQValue"] = scalarMean(qArrays)
            return metrics
        }
        await reportTraining(previousRound, callbacks: callbacks)
        return true
    }

    /// Applies the errors of all but the latest `count` gradient steps.
    ///
    /// Reading the errors of a step waits for it. Keeping as many as may still be running costs no
    /// time, and always keeping the same number makes training repeatable.
    private func applyPriorityUpdates(keeping count: Int) {
        while priorityUpdates.count > count {
            let update = priorityUpdates.removeFirst()
            buffer?.updatePriorities(
                of: update.transitions, errors: update.errors.asArray(Float.self))
        }
    }

    func gradientStepsFinished() {
        applyPriorityUpdates(keeping: 0)
    }

    private func buildCompiledStep() -> ([MLXArray]) -> [MLXArray] {
        if let step = compiledStep { return step }

        let gamma = Float(config.gamma)
        let maxGradNorm = config.maxGradNorm.map { Float($0) }
        let doubleQ = config.doubleQ
        let hasDiscounts = config.nSteps > 1
        let hasWeights = config.prioritizedReplay != nil
        let p = policy
        let t = targetPolicy
        let opt = optimizer

        let qNetVG = valueAndGrad(model: p) {
            (model: DQNPolicy, args: [MLXArray]) -> [MLXArray] in
            let (loss, absTD, meanQ) = DQN.qNetLossAndMetrics(
                model, obs: args[0], actions: args[1], targetQ: args[2],
                weights: hasWeights ? args[3] : nil
            )
            let metrics = [MLX.mean(absTD), meanQ] + (hasWeights ? [absTD] : [])
            return [loss] + metrics.map { MLX.stopGradient($0) }
        }

        t.setTrainingMode(false)
        p.setTrainingMode(true)

        let stepBody: ([MLXArray]) -> [MLXArray] = { (args: [MLXArray]) -> [MLXArray] in
            let obs = args[0]
            let actions = args[1]
            let nextObs = args[2]
            let rewards = args[3]
            let dones = args[4]
            var optional = args.dropFirst(5)
            let discounts = hasDiscounts ? optional.popFirst() : nil
            let weights = hasWeights ? optional.popFirst() : nil
            let nextActionMasks = optional.popFirst()

            let targetQValues = DQN.computeTargetQ(
                target: t, online: doubleQ ? p : nil, nextObs: nextObs,
                nextActionMasks: nextActionMasks, rewards: rewards, dones: dones, gamma: gamma,
                discounts: discounts
            )
            let detachedTargetQ = MLX.stopGradient(targetQValues)

            var (values, grads) = qNetVG(
                p, [obs, actions, detachedTargetQ] + (weights.map { [$0] } ?? []))

            if let maxGradNorm {
                grads = DQN.clipGradients(grads, maxNorm: maxGradNorm)
            }

            opt.update(model: p, gradients: grads)
            return values
        }

        let step = compile(inputs: [p, t, opt], outputs: [p, opt], stepBody)
        compiledStep = step
        return step
    }

    /// The learning target of each transition, with shape `[batch, 1]`.
    ///
    /// - Parameters:
    ///   - online: The network that picks the next action, or `nil` for `target` itself.
    ///   - nextActionMasks: The actions that each next state allows, or `nil` for all of them.
    ///   - discounts: The discount of each next state, or `nil` for `gamma`.
    static func computeTargetQ(
        target: DQNPolicy,
        online: DQNPolicy?,
        nextObs: MLXArray,
        nextActionMasks: MLXArray? = nil,
        rewards: MLXArray,
        dones: MLXArray,
        gamma: Float,
        discounts: MLXArray? = nil
    ) -> MLXArray {
        let nextQ = DQNMath.nextQ(
            targetValues: target(obs: nextObs),
            onlineValues: online.map { valuesInEvaluationMode(of: $0, obs: nextObs) },
            actionMasks: nextActionMasks)
        return DQNMath.target(
            rewards: rewards,
            dones: dones,
            nextQ: nextQ,
            gamma: gamma,
            discounts: discounts
        )
    }

    /// Computes Q-values without dropout, and leaves the network in the mode it was in.
    private static func valuesInEvaluationMode(of policy: DQNPolicy, obs: MLXArray) -> MLXArray {
        let wasTraining = policy.training
        policy.setTrainingMode(false)
        defer { policy.setTrainingMode(wasTraining) }
        return policy(obs: obs)
    }

    private static func qNetLossAndMetrics(
        _ qNet: DQNPolicy,
        obs: MLXArray,
        actions: MLXArray,
        targetQ: MLXArray,
        weights: MLXArray?
    ) -> (loss: MLXArray, absTD: MLXArray, meanQ: MLXArray) {
        let qValues = qNet(obs: obs)
        let selectedQ = DQNMath.selectedQ(qValues, actions: actions)
        let loss = DQNMath.loss(selectedQ: selectedQ, targetQ: targetQ, weights: weights)
        return (loss, MLX.abs(selectedQ - targetQ), MLX.mean(qValues))
    }

    private static func clipGradients(_ gradients: ModuleParameters, maxNorm: Float)
        -> ModuleParameters
    {
        let flattened = Dictionary(uniqueKeysWithValues: gradients.flattened())
        var totalNormSq = MLXArray(0.0)
        for (_, grad) in flattened.sorted(by: { $0.key < $1.key }) {
            totalNormSq = totalNormSq + MLX.sum(grad ** 2)
        }
        let totalNorm = MLX.sqrt(totalNormSq)
        let clipCoef = MLX.minimum(maxNorm / (totalNorm + 1e-6), 1.0)
        var clipped: [String: MLXArray] = [:]
        for (key, grad) in flattened {
            clipped[key] = grad * clipCoef
        }
        return ModuleParameters.unflattened(clipped)
    }

    /// Updates the target network once `targetUpdateInterval` transitions have been collected.
    func collectedTransitions(_ count: Int) throws {
        stepsSinceTargetUpdate += count
        guard stepsSinceTargetUpdate >= config.targetUpdateInterval else { return }
        stepsSinceTargetUpdate %= config.targetUpdateInterval
        try updateTarget()
    }

    private func updateTarget() throws {
        let qNetParams = policy.parameters()
        let targetParams = targetPolicy.parameters()
        let updated = polyakUpdate(target: targetParams, source: qNetParams, tau: config.tau)
        do {
            try targetPolicy.update(parameters: updated, verify: .noUnusedKeys)
        } catch {
            throw GymnazoError.operationFailed(
                "Failed to update DQN target network: \(error)"
            )
        }
        targetPolicy.setTrainingMode(false)
        eval(targetPolicy.parameters())
    }
}
