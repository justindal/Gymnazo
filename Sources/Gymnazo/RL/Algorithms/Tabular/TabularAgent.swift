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
    private var shouldContinue: Bool = true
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

        var state = try stateIndex(
            for: environment.reset(
                seed: environmentSeed(randomSeed, timesteps: timesteps), options: nil
            ).obs)
        var action = selectAction(state: state)
        var episodeReward: Double = 0
        var episodeLength: Int = 0

        while timesteps < totalTimesteps {
            try Task.checkCancellation()
            await runWaitingCalls()
            guard shouldContinue else { break }

            if updateRule == .qLearning {
                action = selectAction(state: state)
            }

            let step = try environment.step(MLXArray(Int32(action)))
            let reward = step.reward
            let nextState = try stateIndex(for: step.obs)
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
                futureQ = qValues[cell(nextState, greedyAction(state: nextState))]
            case (false, .sarsa):
                let nextA = selectAction(state: nextState)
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

                state = try stateIndex(for: environment.reset().obs)
                action = selectAction(state: state)
            } else {
                state = nextState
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
        try beginSession()
        defer { endSession() }
        guard var environment = env else {
            throw GymnazoError.invalidState("TabularAgent.evaluate requires an environment.")
        }

        shouldContinue = true
        var recorder = EvaluationRecorder()
        for _ in 0..<episodes {
            try Task.checkCancellation()
            var obs = try environment.reset().obs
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
                let state = Int32(try stateIndex(for: obs))
                let action = MLXArray(predict(state: state, deterministic: deterministic))

                let step = try environment.step(action)
                episodeReward += step.reward
                episodeLength += 1
                done = step.terminated || step.truncated
                obs = step.obs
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

    /// Returns the greedy action for `state`, or an epsilon-greedy one when `deterministic` is `false`.
    public func predict(state: Int32, deterministic: Bool = true) -> Int32 {
        let state = Int(state)
        return Int32(deterministic ? greedyAction(state: state) : selectAction(state: state))
    }

    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray {
        let state = Int32(flatIndex(for: observation))
        return MLXArray(predict(state: state, deterministic: deterministic))
    }

    /// Returns the action for a typed observation.
    public func act(
        observation: SpaceValue,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        let state = try stateIndex(for: observation)
        return .discrete(Int(predict(state: Int32(state), deterministic: deterministic)))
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
        let states = try Self.stateSpaceInfo(from: environment.observationSpace)
        guard states.numStates == numStates, states.strides == stateStrides,
            (environment.actionSpace as? Discrete)?.n == numActions
        else {
            throw GymnazoError.invalidConfiguration(
                "The environment does not fit the agent's table of \(numStates) states and "
                    + "\(numActions) actions.")
        }
        env = environment
    }

    /// Replaces the timestep counter, exploration rate and Q-table.
    ///
    /// `qTable` must have shape `[numStates, numActions]`.
    public func restore(timesteps: Int, explorationRate: Double, qTable: MLXArray) {
        self.timesteps = timesteps
        self.explorationRate = explorationRate
        self.qValues = Self.values(of: qTable, numStates: numStates, numActions: numActions)
    }

    private func beginSession() throws {
        guard !isSessionRunning else {
            throw GymnazoError.invalidState("Training or evaluation is already running.")
        }
        isSessionRunning = true
    }

    private func endSession() {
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

    /// The best known action, or the first of several equally good ones.
    private func greedyAction(state: Int) -> Int {
        precondition((0..<numStates).contains(state), "State \(state) is outside the table.")
        var best = 0
        for action in 1..<max(1, numActions)
        where qValues[cell(state, action)] > qValues[cell(state, best)] {
            best = action
        }
        return best
    }

    private func selectAction(state: Int) -> Int {
        var k = nextKey(for: &key, stream: .cpu)
        let random = MLX.uniform(0.0..<1.0, key: k, stream: .cpu)
        if Double(random.scalarValue(Float.self)) < explorationRate {
            k = nextKey(for: &key, stream: .cpu)
            return Int(actionSpace.sample(key: k).singletonValue(Int32.self))
        }
        return greedyAction(state: state)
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
