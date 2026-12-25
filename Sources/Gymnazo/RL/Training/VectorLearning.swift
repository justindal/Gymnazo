import MLX

/// An agent that trains on several copies of an environment at once.
protocol VectorLearner: EvaluatingAgent {
    /// Trains on `vector` until the agent has taken `totalTimesteps` steps or stops.
    func train<Vector: TrainingVector>(
        on vector: inout Vector, totalTimesteps: Int, callbacks: LearnCallbacks?,
        resetProgress: Bool
    ) async throws
}

extension VectorLearner {
    func learn<Vector: TrainingVector>(
        on makeVector: () async throws -> Vector, totalTimesteps: Int, callbacks: LearnCallbacks?,
        resetProgress: Bool
    ) async throws {
        try beginSession()
        defer { endSession() }
        guard totalTimesteps > 0 else {
            throw GymnazoError.invalidConfiguration("Training timesteps must be positive.")
        }
        var vector = try await makeVector()
        do {
            try await train(
                on: &vector, totalTimesteps: totalTimesteps, callbacks: callbacks,
                resetProgress: resetProgress)
        } catch {
            await vector.close(isolation: self)
            throw error
        }
        await vector.close(isolation: self)
    }

    /// Runs `body` with callback objects attached.
    func withCallbacks(
        _ callbacks: [any Callback], logger: (any Logger)?, logInterval: Int, totalTimesteps: Int,
        resetProgress: Bool, _ body: () async throws -> Void
    ) async throws {
        try startCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress)
        defer { finishCallbacks() }
        try await body()
        try callbackRunner?.throwCallbackError()
    }

    /// Creates `count` environments that the agent can act in.
    func makeCopies(
        _ count: Int, space: any Space, make: @Sendable () async throws -> sending any Env
    ) async throws -> EnvTrainingVector {
        guard count > 0 else { throw GymnazoError.invalidNumEnvs(count) }
        var environments: [any Env] = []
        for _ in 0..<count {
            let environment = try await make()
            try checkSpaces(of: environment)
            environments.append(environment)
        }
        return EnvTrainingVector(
            environments, space: space, maskedActionCount: maskedActionCount)
    }

    func erasedVector(
        _ environments: [AnyValueEnvironment], observationSpace: any Space, actionSpace: any Space
    ) throws -> ErasedTrainingVector {
        for environment in environments {
            try requireMatchingSpace(
                arraySpace(for: environment.observationSpace), agent: observationSpace,
                role: "observation")
            let actions = try arraySpace(for: environment.actionSpace)
            try requireMatchingSpace(actions, agent: actionSpace, role: "action")
            try requireActionsFromZero(actions)
        }
        return try ErasedTrainingVector(
            environments, space: observationSpace, maskedActionCount: maskedActionCount)
    }
}

extension DQN {
    /// Trains on several copies of an environment at once.
    ///
    /// The agent creates the copies, chooses their actions together, resets each one when its
    /// episode ends, and closes them after training:
    ///
    /// ```swift
    /// try await agent.learn(copies: 8, totalTimesteps: 100_000) { try MyEnv() }
    /// ```
    ///
    /// Timesteps count the steps of every copy. The environments don't end long episodes by
    /// themselves, so wrap them in ``TimeLimit`` or create them with `Gymnazo.make`. Wrappers with
    /// running statistics, such as ``NormalizeObservation``, keep separate ones in each copy.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await learn(
            on: { try await makeCopies(copies, space: qNet.observationSpace, make: make) },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on several copies of an environment while running callback objects.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                copies: copies, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress, make: make)
        }
    }

    /// Trains on environments from `Gymnazo.makeValue`.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await learn(
            on: {
                try erasedVector(
                    environments, observationSpace: qNet.observationSpace,
                    actionSpace: qNet.actionSpace)
            },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on environments from `Gymnazo.makeValue` while running callback objects.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                environments: environments, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress)
        }
    }
}

extension PPO {
    /// Trains on several copies of an environment at once.
    ///
    /// The agent creates the copies, chooses their actions together, resets each one when its
    /// episode ends, and closes them after training:
    ///
    /// ```swift
    /// try await agent.learn(copies: 8, totalTimesteps: 100_000) { try MyEnv() }
    /// ```
    ///
    /// Timesteps count the steps of every copy. The environments don't end long episodes by
    /// themselves, so wrap them in ``TimeLimit`` or create them with `Gymnazo.make`. Wrappers with
    /// running statistics, such as ``NormalizeObservation``, keep separate ones in each copy.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await learn(
            on: { try await makeCopies(copies, space: policy.observationSpace, make: make) },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on several copies of an environment while running callback objects.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                copies: copies, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress, make: make)
        }
    }

    /// Trains on environments from `Gymnazo.makeValue`.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await learn(
            on: {
                try erasedVector(
                    environments, observationSpace: policy.observationSpace,
                    actionSpace: policy.actionSpace)
            },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on environments from `Gymnazo.makeValue` while running callback objects.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                environments: environments, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress)
        }
    }
}

extension SAC {
    /// Trains on several copies of an environment at once.
    ///
    /// The agent creates the copies, chooses their actions together, resets each one when its
    /// episode ends, and closes them after training:
    ///
    /// ```swift
    /// try await agent.learn(copies: 8, totalTimesteps: 100_000) { try MyEnv() }
    /// ```
    ///
    /// Timesteps count the steps of every copy. The environments don't end long episodes by
    /// themselves, so wrap them in ``TimeLimit`` or create them with `Gymnazo.make`. Wrappers with
    /// running statistics, such as ``NormalizeObservation``, keep separate ones in each copy.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await learn(
            on: { try await makeCopies(copies, space: policy.observationSpace, make: make) },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on several copies of an environment while running callback objects.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                copies: copies, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress, make: make)
        }
    }

    /// Trains on environments from `Gymnazo.makeValue`.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await learn(
            on: {
                try erasedVector(
                    environments, observationSpace: policy.observationSpace,
                    actionSpace: policy.actionSpace)
            },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on environments from `Gymnazo.makeValue` while running callback objects.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                environments: environments, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress)
        }
    }
}

extension TD3 {
    /// Trains on several copies of an environment at once.
    ///
    /// The agent creates the copies, chooses their actions together, resets each one when its
    /// episode ends, and closes them after training:
    ///
    /// ```swift
    /// try await agent.learn(copies: 8, totalTimesteps: 100_000) { try MyEnv() }
    /// ```
    ///
    /// Timesteps count the steps of every copy. The environments don't end long episodes by
    /// themselves, so wrap them in ``TimeLimit`` or create them with `Gymnazo.make`. Wrappers with
    /// running statistics, such as ``NormalizeObservation``, keep separate ones in each copy.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await learn(
            on: { try await makeCopies(copies, space: policy.observationSpace, make: make) },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on several copies of an environment while running callback objects.
    ///
    /// - Parameters:
    ///   - copies: The number of environments.
    ///   - totalTimesteps: Target number of steps, summed over the copies.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    ///   - make: Creates one environment.
    public func learn(
        copies: Int,
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true,
        make: @Sendable () async throws -> sending any Env
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                copies: copies, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress, make: make)
        }
    }

    /// Trains on environments from `Gymnazo.makeValue`.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Optional training, progress, and episode callbacks.
    ///   - resetProgress: Whether to restart the progress counters.
    /// - Throws: ``GymnazoError`` when the environments don't fit the agent.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await learn(
            on: {
                try erasedVector(
                    environments, observationSpace: policy.observationSpace,
                    actionSpace: policy.actionSpace)
            },
            totalTimesteps: totalTimesteps, callbacks: callbacks, resetProgress: resetProgress)
    }

    /// Trains on environments from `Gymnazo.makeValue` while running callback objects.
    ///
    /// - Parameters:
    ///   - environments: Environments owned by this training run.
    ///   - totalTimesteps: Target number of steps, summed over the environments.
    ///   - callbacks: Callbacks to run, such as ``EvalCallback`` or ``CheckpointCallback``.
    ///   - logger: Optional logger for episode, timing, and training metrics.
    ///   - logInterval: Minimum number of timesteps between log entries.
    ///   - events: Optional closures for UI updates.
    ///   - resetProgress: Whether to restart the progress counters.
    public func learn(
        environments: [AnyValueEnvironment],
        totalTimesteps: Int,
        callbacks: sending [any Callback],
        logger: sending (any Logger)? = nil,
        logInterval: Int = 1_000,
        events: LearnCallbacks? = nil,
        resetProgress: Bool = true
    ) async throws {
        try await withCallbacks(
            callbacks, logger: logger, logInterval: logInterval, totalTimesteps: totalTimesteps,
            resetProgress: resetProgress
        ) {
            try await learn(
                environments: environments, totalTimesteps: totalTimesteps, callbacks: events,
                resetProgress: resetProgress)
        }
    }
}
