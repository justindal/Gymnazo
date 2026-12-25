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
    private var explorationGenerator: SeededGenerator
    private var compiledStep: (([MLXArray]) -> [MLXArray])?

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

        var lastObs = try environment.reset(
            seed: environmentSeed(randomSeed, timesteps: timesteps), options: nil
        ).obs
        try requireObservation(lastObs, in: policy.observationSpace)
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

            let action = exploratoryAction().map { MLXArray([$0]) } ?? selectAction(obs: lastObs)
            let step = try environment.step(action)
            let reward = Float(step.reward)
            let terminated = step.terminated
            let truncated = step.truncated

            episodeReward += Double(reward)
            episodeLength += 1

            let bufferNextObs =
                step.info[EnvInfoKey.finalObservation]?.cast(MLXArray.self)
                ?? step.obs

            try buffer?.add(
                obs: lastObs,
                action: action,
                reward: MLXArray(reward),
                nextObs: bufferNextObs,
                terminated: terminated,
                truncated: truncated
            )

            try MLXEval.evaluate(action, bufferNextObs)

            if terminated || truncated {
                await callbacks?.onEpisodeEnd?(episodeReward, episodeLength)
                callbackRunner?.episodeEnded(reward: episodeReward, length: episodeLength)
                episodeReward = 0
                episodeLength = 0
                lastObs = try requireObservation(
                    environment.reset().obs, in: policy.observationSpace)
                collectedEpisodes += 1
            } else {
                lastObs = try requireObservation(step.obs, in: policy.observationSpace)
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
        try beginSession()
        defer { endSession() }
        guard var environment = env else {
            throw GymnazoError.invalidState("DQN.evaluate requires an environment.")
        }

        shouldContinue = true
        var recorder = EvaluationRecorder()
        for _ in 0..<episodes {
            try Task.checkCancellation()
            var obs = try environment.reset().obs
            try requireObservation(obs, in: policy.observationSpace)
            var done = false
            var episodeReward: Double = 0
            var episodeLength: Int = 0
            var episodeSuccess: Bool?

            while !done {
                try Task.checkCancellation()
                await runWaitingCalls()
                guard shouldContinue else {
                    self.env = environment
                    return recorder.result
                }
                let action = inferenceAction(observation: obs, deterministic: deterministic)
                let step = try environment.step(action)
                episodeReward += step.reward
                episodeLength += 1
                done = step.terminated || step.truncated
                obs = try requireObservation(step.obs, in: policy.observationSpace)
                episodeSuccess = step.info["is_success"]?.bool ?? episodeSuccess

                if let onSnapshot = callbacks?.onSnapshot {
                    if let output = try? environment.render() {
                        if case .other(let snapshot) = output {
                            await onSnapshot(snapshot)
                        }
                    }
                }

                if let onStep = callbacks?.onStep {
                    if !(await onStep()) {
                        self.env = environment
                        return recorder.result
                    }
                }
            }

            recorder.append(
                reward: episodeReward, length: episodeLength, success: episodeSuccess)
            await callbacks?.onEpisodeEnd?(episodeReward, episodeLength)
        }

        self.env = environment
        return recorder.result
    }

    /// Returns the action for an observation.
    ///
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: [Float],
        deterministic: Bool = true
    ) throws -> PolicyAction {
        let action = inferenceAction(
            observation: try policyInput(MLXArray(observation), for: policy.observationSpace),
            deterministic: deterministic)
        return .discrete(Int(action.reshaped([-1]).asArray(Int32.self)[0]))
    }

    /// Returns one action per observation, for a batch of typed observations.
    public func act(
        observations: [TensorValue<Float>],
        deterministic: Bool = true
    ) throws -> [PolicyAction] {
        guard !observations.isEmpty else { return [] }
        return try batchActions(
            obs: policyInput(observations, for: policy.observationSpace), count: observations.count,
            deterministic: deterministic)
    }

    func batchActions(obs: MLXArray, count: Int, deterministic: Bool) throws -> [PolicyAction] {
        let greedy = selectAction(obs: obs).asArray(Int32.self)
        guard greedy.count == count else {
            throw GymnazoError.invalidState("DQN returned an invalid action batch.")
        }
        return greedy.map { action in
            let explored = deterministic ? nil : exploratoryAction()
            return .discrete(Int(explored ?? action))
        }
    }

    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray {
        if !deterministic, let action = exploratoryAction() {
            return MLXArray([action])
        }
        return selectAction(obs: observation)
    }

    /// Stops training or evaluation shortly after the current step.
    public func stop() {
        shouldContinue = false
    }

    /// The number of timesteps taken so far.
    public var numTimesteps: Int { timesteps }
    /// The current exploration rate.
    public var epsilon: Double { explorationRate }
    var valueObservationShape: [Int]? { policy.observationSpace.shape }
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
        try requireMatchingSpaces(
            of: environment, observationSpace: policy.observationSpace,
            actionSpace: policy.actionSpace)
        env = environment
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

    func setupBuffer(numEnvs: Int = 1) throws {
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
    private func exploratoryAction() -> Int32? {
        guard Double.random(in: 0..<1, using: &explorationGenerator) < explorationRate else {
            return nil
        }
        return Int32.random(in: 0..<Int32(policy.nActions), using: &explorationGenerator)
    }

    private func selectAction(obs: MLXArray) -> MLXArray {
        policy.ensureTrainingMode(false)
        let qValues = policy(obs: obs)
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
        guard var buf = buffer, buf.count >= batchSize else { return false }

        await callbacks?.onPhase?(compiledStep == nil ? .compiling : .updating)
        callbackRunner?.collectionEnded()
        let lr = Float(learningRate.value(at: progressRemaining))
        optimizer.learningRate = lr

        let step = buildCompiledStep()

        var lossArrays: [MLXArray] = []
        var tdArrays: [MLXArray] = []
        var qArrays: [MLXArray] = []
        lossArrays.reserveCapacity(gradientSteps)
        tdArrays.reserveCapacity(gradientSteps)
        qArrays.reserveCapacity(gradientSteps)

        for _ in 0..<gradientSteps {
            try Task.checkCancellation()
            let batch = try buf.sample(batchSize)

            let values = step([batch.obs, batch.actions, batch.nextObs, batch.rewards, batch.dones])
            try gradientRounds.start([values, policy, optimizer], loss: values[0])

            lossArrays.append(values[0])
            tdArrays.append(values[1])
            qArrays.append(values[2])

            self.gradientSteps += 1
        }
        buffer = buf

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

    private func buildCompiledStep() -> ([MLXArray]) -> [MLXArray] {
        if let step = compiledStep { return step }

        let gamma = Float(config.gamma)
        let maxGradNorm = config.maxGradNorm.map { Float($0) }
        let p = policy
        let t = targetPolicy
        let opt = optimizer

        let qNetVG = valueAndGrad(model: p) {
            (model: DQNPolicy, args: [MLXArray]) -> [MLXArray] in
            let (loss, meanAbsTD, meanQ) = DQN.qNetLossAndMetrics(
                model, obs: args[0], actions: args[1], targetQ: args[2]
            )
            return [loss, MLX.stopGradient(meanAbsTD), MLX.stopGradient(meanQ)]
        }

        t.setTrainingMode(false)
        p.setTrainingMode(true)

        let stepBody: ([MLXArray]) -> [MLXArray] = { (args: [MLXArray]) -> [MLXArray] in
            let obs = args[0]
            let actions = args[1]
            let nextObs = args[2]
            let rewards = args[3]
            let dones = args[4]

            let targetQValues = DQN.computeTargetQ(
                target: t, nextObs: nextObs, rewards: rewards, dones: dones, gamma: gamma
            )
            let detachedTargetQ = MLX.stopGradient(targetQValues)

            var (values, grads) = qNetVG(p, [obs, actions, detachedTargetQ])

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

    private static func computeTargetQ(
        target: DQNPolicy,
        nextObs: MLXArray,
        rewards: MLXArray,
        dones: MLXArray,
        gamma: Float
    ) -> MLXArray {
        let nextQValues = target(obs: nextObs)
        let nextQMax = MLX.max(nextQValues, axis: -1, keepDims: true)
        return DQNMath.target(
            rewards: rewards,
            dones: dones,
            nextQ: nextQMax,
            gamma: gamma
        )
    }

    private static func qNetLossAndMetrics(
        _ qNet: DQNPolicy,
        obs: MLXArray,
        actions: MLXArray,
        targetQ: MLXArray
    ) -> (loss: MLXArray, tdError: MLXArray, meanQ: MLXArray) {
        let qValues = qNet(obs: obs)
        let selectedQ = DQNMath.selectedQ(qValues, actions: actions)
        let td = selectedQ - targetQ
        let loss = DQNMath.loss(selectedQ: selectedQ, targetQ: targetQ)
        let meanAbsTD = MLX.mean(MLX.abs(td))
        let meanQ = MLX.mean(qValues)
        return (loss, meanAbsTD, meanQ)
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
