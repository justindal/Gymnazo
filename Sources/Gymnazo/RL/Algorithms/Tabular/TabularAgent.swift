import MLX

/// A tabular Q-learning or SARSA agent for discrete observation and action spaces.
///
/// The observation space must be ``Discrete`` or a ``Tuple`` of ``Discrete`` spaces.
///
/// ```swift
/// let agent = TabularAgent(env: try await Gymnazo.make("FrozenLake"), updateRule: .qLearning)
/// try await agent.learn(totalTimesteps: 100_000, callbacks: nil)
/// ```
public actor TabularAgent {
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
    private var qTable: MLXArray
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
        self.qTable = MLX.zeros([numStates, numActions])
        self.explorationRate = config.epsilon
        self.randomSeed = seed
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
    }

    /// Creates an agent from a saved table and counters.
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
        self.qTable = qTable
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
    public init(
        env: sending any Env,
        updateRule: UpdateRule,
        config: TabularConfig = TabularConfig(),
        seed: UInt64? = nil
    ) {
        guard let act = env.actionSpace as? Discrete else {
            preconditionFailure("TabularAgent requires a Discrete action space.")
        }

        let info = Self.stateSpaceInfo(from: env.observationSpace)

        self.env = env
        self.updateRule = updateRule
        self.config = config
        self.numStates = info.numStates
        self.numActions = act.n
        self.actionSpace = Discrete(n: act.n)
        self.stateStrides = info.strides
        self.qTable = MLX.zeros([info.numStates, act.n])
        self.explorationRate = config.epsilon
        self.randomSeed = seed
        self.key = MLX.key(seed ?? UInt64.random(in: 0..<UInt64.max))
    }

    /// Returns the number of states for an observation space and the strides that map a ``Tuple`` observation to a state index.
    public static func stateSpaceInfo(
        from observationSpace: any Space
    ) -> (numStates: Int, strides: [Int]) {
        if let discrete = observationSpace as? Discrete {
            return (discrete.n, [])
        }
        if let tuple = observationSpace as? Tuple {
            let dims = tuple.spaces.compactMap { ($0 as? Discrete)?.n }
            precondition(
                dims.count == tuple.spaces.count,
                "All Tuple components must be Discrete for tabular methods.")
            var strides = Array(repeating: 1, count: dims.count)
            for i in stride(from: dims.count - 2, through: 0, by: -1) {
                strides[i] = strides[i + 1] * dims[i + 1]
            }
            return (dims.reduce(1, *), strides)
        }
        preconditionFailure(
            "TabularAgent requires Discrete or Tuple(Discrete...) observation space.")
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

        var state = flatIndex(
            for: try environment.reset(
                seed: environmentSeed(randomSeed, timesteps: timesteps), options: nil
            ).obs)
        var action = selectAction(state: state)
        var episodeReward: Double = 0
        var episodeLength: Int = 0

        while timesteps < totalTimesteps {
            try Task.checkCancellation()
            guard shouldContinue else { break }

            if updateRule == .qLearning {
                action = selectAction(state: state)
            }

            let step = try environment.step(action)
            let reward = step.reward
            let nextState = flatIndex(for: step.obs)
            let terminated = step.terminated
            let truncated = step.truncated

            episodeReward += reward
            episodeLength += 1

            let currentQ = qTable[state, action]
            let futureQ: MLXArray
            var nextAction: MLXArray?

            switch (terminated, updateRule) {
            case (true, _):
                futureQ = MLXArray(0.0)
            case (false, .qLearning):
                futureQ = qTable[nextState].max(stream: .cpu)
            case (false, .sarsa):
                let nextA = selectAction(state: nextState)
                futureQ = qTable[nextState, nextA]
                nextAction = nextA
            }

            let newQ = tdUpdate(currentQ, reward: reward, futureQ)
            qTable[state, action] = newQ
            eval(qTable)

            if terminated || truncated {
                explorationRate = max(config.minEpsilon, explorationRate * config.epsilonDecay)

                await callbacks?.onEpisodeEnd?(episodeReward, episodeLength)
                callbackRunner?.episodeEnded(reward: episodeReward, length: episodeLength)
                episodeReward = 0
                episodeLength = 0

                state = flatIndex(for: try environment.reset().obs)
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
                let stateIdx: Int32 = flatIndex(for: obs).scalarValue(Int32.self)
                let actionIndex = predict(state: stateIdx, deterministic: deterministic)
                let action = MLXArray(actionIndex)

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
        if !deterministic {
            var k = nextKey(for: &key, stream: .cpu)
            let random = MLX.uniform(0.0..<1.0, key: k, stream: .cpu)
            if Double(random.scalarValue(Float.self)) < explorationRate {
                k = nextKey(for: &key, stream: .cpu)
                let sample = actionSpace.sample(key: k)
                return sample.singletonValue(Int32.self)
            }
        }
        let action = MLX.argMax(qTable[Int(state)], stream: .cpu).asType(.int32, stream: .cpu)
        return action.scalarValue(Int32.self)
    }

    func inferenceAction(observation: MLXArray, deterministic: Bool) -> MLXArray {
        let state = flatIndex(for: observation).scalarValue(Int32.self)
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

    /// Stops training or evaluation at the next step.
    public func stop() {
        shouldContinue = false
    }

    /// The number of timesteps taken so far.
    public var numTimesteps: Int { timesteps }
    /// The current exploration rate.
    public var epsilon: Double { explorationRate }
    var table: MLXArray { qTable }
    var strides: [Int] { stateStrides }

    /// The Q-table as a flat array, row by row.
    public func tableValues() -> [Float] {
        eval(qTable)
        return qTable.asArray(Float.self)
    }

    /// Attaches the environment used by ``learn(totalTimesteps:callbacks:resetProgress:)`` and ``evaluate(episodes:deterministic:callbacks:)``.
    ///
    /// - Throws: ``GymnazoError/invalidState(_:)`` while training or evaluation is running.
    public func setEnv(_ environment: sending any Env) throws {
        guard !isSessionRunning else {
            throw GymnazoError.invalidState(
                "Cannot replace an environment during training or evaluation.")
        }
        env = environment
    }

    /// Replaces the timestep counter, exploration rate and Q-table.
    public func restore(timesteps: Int, explorationRate: Double, qTable: MLXArray) {
        self.timesteps = timesteps
        self.explorationRate = explorationRate
        self.qTable = qTable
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

    private func tdUpdate(_ currentQ: MLXArray, reward: Double, _ futureQ: MLXArray) -> MLXArray {
        Device.withDefaultDevice(.cpu) {
            currentQ + config.learningRate * (reward + config.gamma * futureQ - currentQ)
        }
    }

    private func selectAction(state: MLXArray) -> MLXArray {
        var k = nextKey(for: &key, stream: .cpu)
        let random = MLX.uniform(0.0..<1.0, key: k, stream: .cpu)
        if Double(random.scalarValue(Float.self)) < explorationRate {
            k = nextKey(for: &key, stream: .cpu)
            return actionSpace.sample(key: k)
        }
        return MLX.argMax(qTable[state], stream: .cpu).asType(.int32, stream: .cpu)
    }

    private func flatIndex(for obs: MLXArray) -> MLXArray {
        guard !stateStrides.isEmpty else { return obs }
        eval(obs)
        let values = obs.asArray(Int32.self)
        var idx: Int32 = 0
        for (v, s) in zip(values, stateStrides) {
            idx += v * Int32(s)
        }
        return MLXArray(idx)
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
        guard (0..<numStates).contains(index) else {
            throw GymnazoError.invalidState("A tabular observation is outside the state table.")
        }
        return index
    }
}
