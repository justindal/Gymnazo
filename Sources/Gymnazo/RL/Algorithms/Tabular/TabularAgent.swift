import Dispatch
import MLX

/// A tabular Q-learning or SARSA agent for discrete observation and action spaces.
///
/// The observation space must be ``Discrete`` or a ``Tuple`` of ``Discrete`` spaces.
///
/// ```swift
/// let agent = try TabularAgent(env: try await Gymnazo.make("FrozenLake"), updateRule: .qLearning)
/// try await agent.learn(totalTimesteps: 100_000, callbacks: nil)
/// ```
///
/// When the environment reports an ``EnvInfoKey/actionMask``, the agent only chooses and learns from
/// allowed actions. Turn that off with ``TabularConfig/usesActionMasks``.
public actor TabularAgent: QueuedAgent {
    nonisolated let queue = DispatchSerialQueue(label: "Gymnazo.TabularAgent")
    var nextWaitingCalls = DispatchTime.now()

    /// Runs the agent on its own queue, so training never blocks Swift's shared threads.
    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    /// The temporal-difference update the agent uses.
    public enum UpdateRule: String, Sendable, Codable {
        case qLearning
        case sarsa
    }

    /// The temporal-difference update the agent uses.
    public let updateRule: UpdateRule
    /// Learning and exploration settings.
    public let config: TabularConfig
    /// The number of rows in the table.
    public let numStates: Int
    /// The number of columns in the table.
    public let numActions: Int

    var env: (any Env)?
    private let actionSpace: Discrete
    private let stateStrides: [Int]
    private let randomSeed: UInt64?
    /// The Q-table, row by row. Each step touches one or two cells, so it stays out of MLX.
    private var qValues: [Float]
    private var key: MLXArray
    private var explorationRate: Double
    private(set) var timesteps: Int = 0
    private var totalTimesteps: Int = 0
    var shouldContinue: Bool = true
    private(set) var isSessionRunning = false
    var callbackRunner: CallbackRunner?

    /// Creates an agent with a zero table and no environment.
    ///
    /// Attach an environment with ``setEnv(_:)`` before training.
    ///
    /// - Parameters:
    ///   - updateRule: The temporal-difference update.
    ///   - config: Learning and exploration settings.
    ///   - numStates: The number of states.
    ///   - numActions: The number of actions.
    ///   - seed: The PRNG seed, or `nil` for a random one.
    ///   - stateStrides: Strides that map a ``Tuple`` observation to a state index. Empty for ``Discrete``.
    public init(
        updateRule: UpdateRule,
        config: TabularConfig,
        numStates: Int,
        numActions: Int,
        seed: UInt64? = nil,
        stateStrides: [Int] = []
    ) {
        self.env = nil
        self.updateRule = updateRule
        self.config = config
        self.numStates = numStates
        self.numActions = numActions
        self.actionSpace = Discrete(n: numActions)
        self.stateStrides = stateStrides
        self.qValues = [Float](repeating: 0, count: numStates * numActions)
        self.explorationRate = config.epsilon
        self.randomSeed = seed
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
    }

    /// Creates an agent from a saved table and counters.
    ///
    /// `qTable` must have shape `[numStates, numActions]`.
    public init(
        updateRule: UpdateRule,
        config: TabularConfig,
        numStates: Int,
        numActions: Int,
        seed: UInt64? = nil,
        stateStrides: [Int] = [],
        qTable: MLXArray,
        timesteps: Int,
        explorationRate: Double,
        env: sending (any Env)? = nil
    ) {
        self.env = env
        self.updateRule = updateRule
        self.config = config
        self.numStates = numStates
        self.numActions = numActions
        self.actionSpace = Discrete(n: numActions)
        self.stateStrides = stateStrides
        self.qValues = Self.values(of: qTable, numStates: numStates, numActions: numActions)
        self.timesteps = timesteps
        self.explorationRate = explorationRate
        self.randomSeed = seed
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
    }

    /// Creates an agent sized for `env`.
    ///
    /// - Parameters:
    ///   - env: The environment to train in. Its action space must be ``Discrete``.
    ///   - updateRule: The temporal-difference update.
    ///   - config: Learning and exploration settings.
    ///   - seed: The PRNG seed, or `nil` for a random one.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit a table.
    public init(
        env: sending any Env,
        updateRule: UpdateRule,
        config: TabularConfig = TabularConfig(),
        seed: UInt64? = nil
    ) throws {
        try requireMLX()
        guard let act = env.actionSpace as? Discrete else {
            throw GymnazoError.invalidActionType(
                expected: "Discrete",
                actual: String(describing: type(of: env.actionSpace))
            )
        }

        try requireActionsFromZero(act)
        let info = try Self.stateSpaceInfo(from: env.observationSpace)

        self.env = env
        self.updateRule = updateRule
        self.config = config
        self.numStates = info.numStates
        self.numActions = act.n
        self.actionSpace = Discrete(n: act.n)
        self.stateStrides = info.strides
        self.qValues = [Float](repeating: 0, count: info.numStates * act.n)
        self.explorationRate = config.epsilon
        self.randomSeed = seed
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
    }

    /// Returns the number of states for an observation space and the strides that map a ``Tuple`` observation to a state index.
    ///
    /// - Throws: ``GymnazoError/invalidObservationType(expected:actual:)`` when the space is neither
    ///   ``Discrete`` nor a ``Tuple`` of ``Discrete`` spaces.
    public static func stateSpaceInfo(
        from observationSpace: any Space
    ) throws -> (numStates: Int, strides: [Int]) {
        if let discrete = observationSpace as? Discrete {
            return (discrete.n, [])
        }
        let spaces = (observationSpace as? Tuple)?.spaces ?? []
        let dims = spaces.compactMap { ($0 as? Discrete)?.n }
        guard !dims.isEmpty, dims.count == spaces.count else {
            throw GymnazoError.invalidObservationType(
                expected: "Discrete or a Tuple of Discrete spaces",
                actual: String(describing: type(of: observationSpace))
            )
        }
        var strides = Array(repeating: 1, count: dims.count)
        for i in stride(from: dims.count - 2, through: 0, by: -1) {
            strides[i] = strides[i + 1] * dims[i + 1]
        }
        return (dims.reduce(1, *), strides)
    }

    /// Trains the agent for `totalTimesteps` environment steps.
    ///
    /// - Parameters:
    ///   - totalTimesteps: The number of steps to take.
    ///   - callbacks: Callbacks for steps, episodes and snapshots.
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
        if resetProgress {
            self.timesteps = 0
            self.explorationRate = config.epsilon
        }
        shouldContinue = true

        guard var environment = env else {
            throw GymnazoError.invalidState(
                "TabularAgent.learn() requires an environment."
            )
        }

        let start = try environment.reset(
            seed: environmentSeed(randomSeed, timesteps: timesteps), options: nil)
        var state = try stateIndex(for: start.obs)
        var mask = try actionMask(in: start.info)
        var action = selectAction(state: state, actionMask: mask)
        var episodeReward: Double = 0
        var episodeLength: Int = 0

        while timesteps < totalTimesteps {
            try Task.checkCancellation()
            await runWaitingCalls()
            guard shouldContinue else { break }

            if updateRule == .qLearning {
                action = selectAction(state: state, actionMask: mask)
            }

            let step = try environment.step(MLXArray(Int32(action)))
            let reward = step.reward
            let nextState = try stateIndex(for: step.obs)
            let nextMask = try actionMask(in: step.info, terminated: step.terminated)
            let terminated = step.terminated
            let truncated = step.truncated

            episodeReward += reward
            episodeLength += 1

            let futureQ: Float
            var nextAction: Int?

            switch (terminated, updateRule) {
            case (true, _):
                futureQ = 0
            case (false, .qLearning):
                let best = greedyAction(state: nextState, actionMask: nextMask)
                futureQ = qValues[cell(nextState, best)]
            case (false, .sarsa):
                let nextA = selectAction(state: nextState, actionMask: nextMask)
                futureQ = qValues[cell(nextState, nextA)]
                nextAction = nextA
            }

            let target = Float(reward) + Float(config.gamma) * futureQ
            let index = cell(state, action)
            qValues[index] += Float(config.learningRate) * (target - qValues[index])

            if terminated || truncated {
                explorationRate = max(config.minEpsilon, explorationRate * config.epsilonDecay)

                await callbacks?.onEpisodeEnd?(episodeReward, episodeLength)
                callbackRunner?.episodeEnded(reward: episodeReward, length: episodeLength)
                episodeReward = 0
                episodeLength = 0

                let reset = try environment.reset()
                state = try stateIndex(for: reset.obs)
                mask = try actionMask(in: reset.info)
                action = selectAction(state: state, actionMask: mask)
            } else {
                state = nextState
                mask = nextMask
                if let nextA = nextAction {
                    action = nextA
                }
            }

            timesteps += 1

            if let onStep = callbacks?.onStep {
                let cont = await onStep(timesteps, totalTimesteps, explorationRate)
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
        }

        self.env = environment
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

    /// Returns the greedy action for `state`, or an epsilon-greedy one when `deterministic` is `false`.
    public func predict(state: Int32, deterministic: Bool = true) -> Int32 {
        Int32(chooseAction(state: Int(state), actionMask: nil, deterministic: deterministic))
    }

    var maskedActionCount: Int? { config.usesActionMasks ? numActions : nil }

    func evaluationAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) throws -> MLXArray {
        let state = try stateIndex(for: observation)
        return MLXArray(
            Int32(chooseAction(state: state, actionMask: actionMask, deterministic: deterministic)))
    }

    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray {
        inferenceAction(observation: observation, actionMask: nil, deterministic: deterministic)
    }

    func inferenceAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) -> MLXArray {
        let state = flatIndex(for: observation)
        return MLXArray(
            Int32(chooseAction(state: state, actionMask: actionMask, deterministic: deterministic)))
    }

    /// Returns the action for a typed observation.
    ///
    /// ```swift
    /// let action = try await agent.act(observation: .discrete(state), actionMask: step.actionMask)
    /// ```
    ///
    /// - Parameters:
    ///   - observation: The observation.
    ///   - actionMask: Which actions are allowed, one flag per action, or `nil` for all of them.
    ///   - deterministic: Whether to return the best known action instead of exploring.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation is outside the table, or the
    ///   mask has the wrong length or allows no action.
    public func act(
        observation: SpaceValue,
        actionMask: [Bool]? = nil,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        let state = try stateIndex(for: observation)
        let mask = try actionMask.map { try checkedActionMask($0, count: numActions) }
        return .discrete(
            chooseAction(state: state, actionMask: mask, deterministic: deterministic))
    }

    /// Stops training or evaluation shortly after the current step.
    public func stop() {
        shouldContinue = false
    }

    /// The number of timesteps taken so far.
    public var numTimesteps: Int { timesteps }
    /// The current exploration rate.
    public var epsilon: Double { explorationRate }
    var table: MLXArray { MLXArray(qValues, [numStates, numActions]) }
    var strides: [Int] { stateStrides }

    /// The Q-table as a flat array, row by row.
    public func tableValues() -> [Float] {
        qValues
    }

    /// Attaches the environment used by ``learn(totalTimesteps:callbacks:resetProgress:)`` and ``evaluate(episodes:deterministic:callbacks:)``.
    ///
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the table, or while training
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
        let states = try Self.stateSpaceInfo(from: environment.observationSpace)
        guard states.numStates == numStates, states.strides == stateStrides,
            (environment.actionSpace as? Discrete)?.n == numActions
        else {
            throw GymnazoError.invalidConfiguration(
                "The environment does not fit the agent's table of \(numStates) states and "
                    + "\(numActions) actions.")
        }
    }

    /// Replaces the timestep counter, exploration rate and Q-table.
    ///
    /// `qTable` must have shape `[numStates, numActions]`.
    public func restore(timesteps: Int, explorationRate: Double, qTable: MLXArray) {
        self.timesteps = timesteps
        self.explorationRate = explorationRate
        self.qValues = Self.values(of: qTable, numStates: numStates, numActions: numActions)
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

    private static func values(of qTable: MLXArray, numStates: Int, numActions: Int) -> [Float] {
        precondition(
            qTable.shape == [numStates, numActions],
            "The Q-table must have shape [\(numStates), \(numActions)], got \(qTable.shape)")
        return qTable.asType(.float32).asArray(Float.self)
    }

    private func cell(_ state: Int, _ action: Int) -> Int {
        state * numActions + action
    }

    /// The mask to follow, or `nil` when the environment reports none or the agent ignores masks.
    private func actionMask(in info: Info, terminated: Bool = false) throws -> [Bool]? {
        try maskedActionCount.flatMap { try info.actionMask(count: $0, terminated: terminated) }
    }

    private func chooseAction(state: Int, actionMask: [Bool]?, deterministic: Bool) -> Int {
        deterministic
            ? greedyAction(state: state, actionMask: actionMask)
            : selectAction(state: state, actionMask: actionMask)
    }

    /// The best known action that the mask allows, or the first of several equally good ones.
    private func greedyAction(state: Int, actionMask: [Bool]?) -> Int {
        precondition((0..<numStates).contains(state), "State \(state) is outside the table.")
        var best = actionMask?.firstIndex(of: true) ?? 0
        for action in (best + 1)..<max(best + 1, numActions)
        where actionMask?[action] != false
            && qValues[cell(state, action)] > qValues[cell(state, best)]
        {
            best = action
        }
        return best
    }

    private func selectAction(state: Int, actionMask: [Bool]?) -> Int {
        var k = nextKey(for: &key, stream: .cpu)
        let random = MLX.uniform(0.0..<1.0, key: k, stream: .cpu)
        if Double(random.scalarValue(Float.self)) < explorationRate {
            k = nextKey(for: &key, stream: .cpu)
            guard let actionMask else {
                return Int(actionSpace.sample(key: k).singletonValue(Int32.self))
            }
            let allowed = actionMask.indices.filter { actionMask[$0] }
            let choice = Discrete(n: allowed.count).sample(key: k)
            return allowed[Int(choice.singletonValue(Int32.self))]
        }
        return greedyAction(state: state, actionMask: actionMask)
    }

    private func flatIndex(for obs: MLXArray) -> Int {
        guard !stateStrides.isEmpty else { return Int(obs.singletonValue(Int32.self)) }
        return zip(obs.asArray(Int32.self), stateStrides).reduce(0) { $0 + Int($1.0) * $1.1 }
    }

    private func stateIndex(for obs: MLXArray) throws -> Int {
        try validated(flatIndex(for: obs))
    }

    private func stateIndex(for observation: SpaceValue) throws -> Int {
        let index: Int
        switch observation {
        case .discrete(let value):
            index = value
        case .tuple(let values):
            guard values.count == stateStrides.count else {
                throw GymnazoError.invalidState(
                    "A tabular tuple observation has the wrong number of elements."
                )
            }
            index = try zip(values, stateStrides).reduce(into: 0) { result, pair in
                guard case .discrete(let value) = pair.0 else {
                    throw GymnazoError.invalidActionType(
                        expected: "discrete tuple observation",
                        actual: String(describing: pair.0)
                    )
                }
                result += value * pair.1
            }
        default:
            throw GymnazoError.invalidActionType(
                expected: "discrete or tuple observation",
                actual: String(describing: observation)
            )
        }
        return try validated(index)
    }

    private func validated(_ state: Int) throws -> Int {
        guard (0..<numStates).contains(state) else {
            throw GymnazoError.invalidState("A tabular observation is outside the state table.")
        }
        return state
    }
}
