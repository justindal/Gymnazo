extension DQN: CallbackTraining {
    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - totalTimesteps: Total environment steps to collect.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress, environment: env)
        defer { finishCallbacks() }
        try await learn(
            totalTimesteps: totalTimesteps, callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }

    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of individual transitions.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn<Environment: ValueEnvironment>(
        environments: [Environment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws
    where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress)
        defer { finishCallbacks() }
        try await learn(
            environments: environments, totalTimesteps: totalTimesteps,
            callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }
}

extension PPO: CallbackTraining {
    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - totalTimesteps: Total environment steps to collect.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress, environment: env)
        defer { finishCallbacks() }
        try await learn(
            totalTimesteps: totalTimesteps, callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }

    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of individual transitions.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn<Environment: ValueEnvironment>(
        environments: [Environment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws
    where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress)
        defer { finishCallbacks() }
        try await learn(
            environments: environments, totalTimesteps: totalTimesteps,
            callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }
}

extension SAC: CallbackTraining {
    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - totalTimesteps: Total environment steps to collect.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress, environment: env)
        defer { finishCallbacks() }
        try await learn(
            totalTimesteps: totalTimesteps, callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }

    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of individual transitions.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn<Environment: ValueEnvironment>(
        environments: [Environment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws
    where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress)
        defer { finishCallbacks() }
        try await learn(
            environments: environments, totalTimesteps: totalTimesteps,
            callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }
}

extension TD3: CallbackTraining {
    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - totalTimesteps: Total environment steps to collect.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress, environment: env)
        defer { finishCallbacks() }
        try await learn(
            totalTimesteps: totalTimesteps, callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }

    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of individual transitions.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn<Environment: ValueEnvironment>(
        environments: [Environment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws
    where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress)
        defer { finishCallbacks() }
        try await learn(
            environments: environments, totalTimesteps: totalTimesteps,
            callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }
}

extension TabularAgent: CallbackTraining {
    /// Trains while running callback objects and logging metrics.
    ///
    /// Callbacks run on the agent between environment steps, so they can evaluate or
    /// save it safely.
    ///
    /// - Parameters:
    ///   - totalTimesteps: Total environment steps to collect.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval,
            totalTimesteps: totalTimesteps, resetProgress: resetProgress, environment: env)
        defer { finishCallbacks() }
        try await learn(
            totalTimesteps: totalTimesteps, callbacks: events, resetProgress: resetProgress)
        try callbackRunner?.throwCallbackError()
    }
}
