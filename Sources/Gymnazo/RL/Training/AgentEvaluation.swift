import MLX

/// The evaluation loop that every agent shares.
protocol EvaluatingAgent: CallbackTraining, QueuedAgent {
    var env: (any Env)? { get set }
    var shouldContinue: Bool { get set }
    func beginSession() throws
    func endSession()
    /// Throws unless the agent can act in `environment`.
    func checkSpaces(of environment: any Env) throws
    func evaluationAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) throws -> MLXArray
}

extension EvaluatingAgent {
    func evaluationAction(
        observation: MLXArray, actionMask: [Bool]?, deterministic: Bool
    ) throws -> MLXArray {
        inferenceAction(
            observation: observation, actionMask: actionMask, deterministic: deterministic)
    }

    func evaluateAttachedEnvironment(
        episodes: Int, deterministic: Bool, callbacks: EvaluateCallbacks?
    ) async throws -> EvaluationResult {
        try beginSession()
        defer { endSession() }
        guard var environment = env else {
            throw GymnazoError.invalidState("\(Self.self).evaluate requires an environment.")
        }
        let result = try await play(
            episodes, on: &environment, deterministic: deterministic, callbacks: callbacks)
        env = environment
        return result
    }

    func evaluateSeparateEnvironment(
        _ environment: any Env, episodes: Int, deterministic: Bool, callbacks: EvaluateCallbacks?
    ) async throws -> EvaluationResult {
        try beginSession()
        defer { endSession() }
        try checkSpaces(of: environment)
        var environment = environment
        defer { environment.close() }
        try NormalizationCheckpoint.fixStatistics(of: &environment, to: env)
        return try await play(
            episodes, on: &environment, deterministic: deterministic, callbacks: callbacks)
    }

    private func play(
        _ episodes: Int, on environment: inout any Env, deterministic: Bool,
        callbacks: EvaluateCallbacks?
    ) async throws -> EvaluationResult {
        func check(_ observation: MLXArray) throws -> MLXArray {
            guard let space = networkObservationSpace else { return observation }
            return try requireObservation(observation, in: space)
        }
        func mask(_ info: Info, terminated: Bool = false) throws -> [Bool]? {
            try maskedActionCount.flatMap { try info.actionMask(count: $0, terminated: terminated) }
        }

        shouldContinue = true
        var recorder = EvaluationRecorder()
        for _ in 0..<episodes {
            try Task.checkCancellation()
            let reset = try environment.reset()
            var obs = try check(reset.obs)
            var actionMask = try mask(reset.info)
            var done = false
            var reward: Double = 0
            var length = 0
            var success: Bool?

            while !done {
                try Task.checkCancellation()
                await runWaitingCalls()
                guard shouldContinue else { return recorder.result }
                let action = try evaluationAction(
                    observation: obs, actionMask: actionMask, deterministic: deterministic)
                let step = try environment.step(action)
                reward += step.reward
                length += 1
                done = step.terminated || step.truncated
                obs = try check(step.obs)
                actionMask = try mask(step.info, terminated: step.terminated)
                success = step.info["is_success"]?.bool ?? success

                if let onSnapshot = callbacks?.onSnapshot,
                    case .other(let snapshot)? = try? environment.render()
                {
                    await onSnapshot(snapshot)
                }
                if let onStep = callbacks?.onStep, !(await onStep()) { return recorder.result }
            }

            recorder.append(reward: reward, length: length, success: success)
            await callbacks?.onEpisodeEnd?(reward, length)
        }
        return recorder.result
    }
}

extension DQN: EvaluatingAgent {
    /// Evaluates the current policy on a separate environment.
    ///
    /// The agent keeps its own environment and closes this one at the end. ``NormalizeObservation``
    /// and ``NormalizeReward`` wrappers around `environment` take the statistics of the matching
    /// wrappers around the agent's environment, and don't update them.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate(
        on environment: sending any Env,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult {
        try await evaluateSeparateEnvironment(
            environment, episodes: episodes, deterministic: deterministic, callbacks: callbacks)
    }

    /// Evaluates the current policy on a typed environment.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate<Environment: ValueEnvironment>(
        on environment: Environment,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult
    where
        Environment.ObservationSpace: SpaceValueConvertible,
        Environment.ActionSpace: SpaceValueConvertible
    {
        try await evaluateSeparateEnvironment(
            ValueEnvAdapter(environment), episodes: episodes, deterministic: deterministic,
            callbacks: callbacks)
    }
}

extension PPO: EvaluatingAgent {
    /// Evaluates the current policy on a separate environment.
    ///
    /// The agent keeps its own environment and closes this one at the end. ``NormalizeObservation``
    /// and ``NormalizeReward`` wrappers around `environment` take the statistics of the matching
    /// wrappers around the agent's environment, and don't update them.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate(
        on environment: sending any Env,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult {
        try await evaluateSeparateEnvironment(
            environment, episodes: episodes, deterministic: deterministic, callbacks: callbacks)
    }

    /// Evaluates the current policy on a typed environment.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate<Environment: ValueEnvironment>(
        on environment: Environment,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult
    where
        Environment.ObservationSpace: SpaceValueConvertible,
        Environment.ActionSpace: SpaceValueConvertible
    {
        try await evaluateSeparateEnvironment(
            ValueEnvAdapter(environment), episodes: episodes, deterministic: deterministic,
            callbacks: callbacks)
    }
}

extension SAC: EvaluatingAgent {
    /// Evaluates the current policy on a separate environment.
    ///
    /// The agent keeps its own environment and closes this one at the end. ``NormalizeObservation``
    /// and ``NormalizeReward`` wrappers around `environment` take the statistics of the matching
    /// wrappers around the agent's environment, and don't update them.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate(
        on environment: sending any Env,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult {
        try await evaluateSeparateEnvironment(
            environment, episodes: episodes, deterministic: deterministic, callbacks: callbacks)
    }

    /// Evaluates the current policy on a typed environment.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate<Environment: ValueEnvironment>(
        on environment: Environment,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult
    where
        Environment.ObservationSpace: SpaceValueConvertible,
        Environment.ActionSpace: SpaceValueConvertible
    {
        try await evaluateSeparateEnvironment(
            ValueEnvAdapter(environment), episodes: episodes, deterministic: deterministic,
            callbacks: callbacks)
    }
}

extension TD3: EvaluatingAgent {
    /// Evaluates the current policy on a separate environment.
    ///
    /// The agent keeps its own environment and closes this one at the end. ``NormalizeObservation``
    /// and ``NormalizeReward`` wrappers around `environment` take the statistics of the matching
    /// wrappers around the agent's environment, and don't update them.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate(
        on environment: sending any Env,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult {
        try await evaluateSeparateEnvironment(
            environment, episodes: episodes, deterministic: deterministic, callbacks: callbacks)
    }

    /// Evaluates the current policy on a typed environment.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate<Environment: ValueEnvironment>(
        on environment: Environment,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult
    where
        Environment.ObservationSpace: SpaceValueConvertible,
        Environment.ActionSpace: SpaceValueConvertible
    {
        try await evaluateSeparateEnvironment(
            ValueEnvAdapter(environment), episodes: episodes, deterministic: deterministic,
            callbacks: callbacks)
    }
}

extension TabularAgent: EvaluatingAgent {
    /// Evaluates the current policy on a separate environment.
    ///
    /// The agent keeps its own environment and closes this one at the end. ``NormalizeObservation``
    /// and ``NormalizeReward`` wrappers around `environment` take the statistics of the matching
    /// wrappers around the agent's environment, and don't update them.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate(
        on environment: sending any Env,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult {
        try await evaluateSeparateEnvironment(
            environment, episodes: episodes, deterministic: deterministic, callbacks: callbacks)
    }

    /// Evaluates the current policy on a typed environment.
    ///
    /// - Parameters:
    ///   - environment: The environment to evaluate on.
    ///   - episodes: Number of episodes to run.
    ///   - deterministic: If `true` (default), never explores.
    ///   - callbacks: Optional callbacks for step and episode events.
    /// - Returns: Statistics for the completed episodes, including when stopped early.
    /// - Throws: ``GymnazoError`` when the environment's spaces don't fit the agent, or while training
    ///   or evaluation is running.
    @discardableResult
    public func evaluate<Environment: ValueEnvironment>(
        on environment: Environment,
        episodes: Int = 10,
        deterministic: Bool = true,
        callbacks: EvaluateCallbacks? = nil
    ) async throws -> EvaluationResult
    where
        Environment.ObservationSpace: SpaceValueConvertible,
        Environment.ActionSpace: SpaceValueConvertible
    {
        try await evaluateSeparateEnvironment(
            ValueEnvAdapter(environment), episodes: episodes, deterministic: deterministic,
            callbacks: callbacks)
    }
}
