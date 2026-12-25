/// One policy/environment interaction frame from a typed collection.
public struct ValueCollectionFrame<Observation: Sendable, Action: Sendable>: Sendable {
    /// The observations, in slot order.
    public let observations: [Observation]
    /// The actions the policy returned, in slot order.
    public let actions: [Action]
    /// The result of applying the actions.
    public let step: ValueVectorStep<Observation>

    /// Creates a collection frame in environment order.
    ///
    /// - Parameters:
    ///   - observations: Observations presented to the policy.
    ///   - actions: Actions returned by the policy.
    ///   - step: Result produced by applying the actions.
    public init(
        observations: [Observation],
        actions: [Action],
        step: ValueVectorStep<Observation>
    ) {
        self.observations = observations
        self.actions = actions
        self.step = step
    }
}

/// A reset result and ordered frames collected from typed environments.
public struct ValueCollection<Observation: Sendable, Action: Sendable>: Sendable {
    /// The reset that started the collection.
    public let reset: ValueVectorReset<Observation>
    /// The collected frames, in order.
    public let frames: [ValueCollectionFrame<Observation, Action>]

    /// Creates a typed collection result.
    ///
    /// - Parameters:
    ///   - reset: Initial reset result.
    ///   - frames: Ordered policy/environment interaction frames.
    public init(
        reset: ValueVectorReset<Observation>,
        frames: [ValueCollectionFrame<Observation, Action>]
    ) {
        self.reset = reset
        self.frames = frames
    }
}

/// Exclusively owns a synchronous typed vector during policy collection.
public actor ValueCollectionSession<Environment: ValueEnvironment> {
    /// Maps one observation per slot to one action per slot.
    public typealias Policy =
        @Sendable ([Environment.Observation]) async throws
        -> [Environment.Action]

    /// The number of sub-environments.
    public nonisolated let numEnvs: Int

    private var environments: SyncValueVectorEnvironment<Environment>
    private var isCollecting = false

    /// Creates a collection session from a non-empty environment list.
    ///
    /// - Parameter environments: Environment instances in stable slot order.
    /// - Throws: If environments is empty.
    public init(environments: consuming [Environment]) throws {
        let vector = try SyncValueVectorEnvironment(
            environments: environments,
            autoresetMode: .sameStep
        )
        self.numEnvs = vector.numEnvs
        self.environments = vector
    }

    /// Collects a fixed number of frames with one batched policy callback.
    ///
    /// - Parameters:
    ///   - steps: Number of vector frames to collect.
    ///   - seed: Optional deterministic reset seed.
    ///   - policy: Batched policy callback returning one action per slot.
    /// - Returns: The reset result and ordered collection frames.
    /// - Throws: If collection is already active, cancellation occurs, or a policy/environment operation fails.
    public func collect(
        steps: Int,
        seed: UInt64? = nil,
        policy: Policy
    ) async throws -> ValueCollection<Environment.Observation, Environment.Action> {
        try await collect(steps: steps, seed: seed, maskedActionCount: nil) { observations, _ in
            try await policy(observations)
        }
    }

    /// Collects frames with a policy that also gets the action mask of each slot.
    ///
    /// - Parameter maskedActionCount: The number of actions, or `nil` to read no masks.
    func collect(
        steps: Int,
        seed: UInt64?,
        maskedActionCount: Int?,
        policy:
            @Sendable ([Environment.Observation], [[Bool]?]) async throws -> [Environment.Action]
    ) async throws -> ValueCollection<Environment.Observation, Environment.Action> {
        guard steps >= 0 else {
            throw GymnazoError.invalidConfiguration("Collection steps must be non-negative.")
        }
        guard !isCollecting else {
            throw GymnazoError.invalidState("A collection session is already running.")
        }
        isCollecting = true
        defer { isCollecting = false }

        let reset = try environments.reset(seed: seed)
        var observations = reset.observations
        var actionMasks = try reset.infos.map { info in
            try maskedActionCount.flatMap { try info.actionMask(count: $0) }
        }
        var frames: [ValueCollectionFrame<Environment.Observation, Environment.Action>] = []
        frames.reserveCapacity(steps)

        for _ in 0..<steps {
            try Task.checkCancellation()
            let actions = try await policy(observations, actionMasks)
            try Task.checkCancellation()
            let step = try environments.step(actions)
            frames.append(
                ValueCollectionFrame(
                    observations: observations,
                    actions: actions,
                    step: step
                )
            )
            observations = step.observations
            actionMasks = try step.infos.indices.map { index in
                let info = step.resetInfos[index] ?? step.infos[index]
                return try maskedActionCount.flatMap { try info.actionMask(count: $0) }
            }
        }
        return ValueCollection(reset: reset, frames: frames)
    }

    /// Closes the session after collection has completed.
    public func close() throws {
        guard !isCollecting else {
            throw GymnazoError.invalidState("Cannot close an active collection session.")
        }
        environments.close()
    }
}
