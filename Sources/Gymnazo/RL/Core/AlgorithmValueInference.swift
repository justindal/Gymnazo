import MLX

extension DQN {
    /// Selects an action from a typed tensor observation.
    ///
    /// - Parameters:
    ///   - observation: The typed float observation.
    ///   - actionMask: Which actions are allowed, one flag per action, or `nil` for all of them.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected typed policy action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space, or the mask has the wrong length or allows no action.
    public func act(
        observation: TensorValue<Float>,
        actionMask: [Bool]? = nil,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        try act(
            observation: observation.elements, actionMask: actionMask,
            deterministic: deterministic)
    }

    /// Selects an action for an ``Env`` observation.
    ///
    /// A materialized array is evaluated and immutable, so it can cross into the agent without a
    /// copy, and it keeps its shape and dtype. The result can be passed to ``Env/step(_:)``.
    ///
    /// ```swift
    /// let action = try await agent.act(observation: reset.obs.materialized())
    /// let step = try env.step(action)
    /// ```
    ///
    /// - Parameters:
    ///   - observation: One evaluated observation.
    ///   - actionMask: Which actions are allowed, one flag per action, or `nil` for all of them.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space, or the mask has the wrong length or allows no action.
    public func act(
        observation: MaterializedArray,
        actionMask: [Bool]? = nil,
        deterministic: Bool = true
    ) throws -> MaterializedArray {
        inferenceAction(
            observation: try policyInput(observation, for: qNet.observationSpace),
            actionMask: try checked(actionMask), deterministic: deterministic
        ).materialized()
    }
}

extension PPO {
    /// Selects an action from a typed tensor observation.
    ///
    /// - Parameters:
    ///   - observation: The typed float observation.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected typed policy action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: TensorValue<Float>,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        try act(observation: observation.elements, deterministic: deterministic)
    }

    /// Selects an action for an ``Env`` observation.
    ///
    /// A materialized array is evaluated and immutable, so it can cross into the agent without a
    /// copy, and it keeps its shape and dtype. The result can be passed to ``Env/step(_:)``.
    ///
    /// ```swift
    /// let action = try await agent.act(observation: reset.obs.materialized())
    /// let step = try env.step(action)
    /// ```
    ///
    /// - Parameters:
    ///   - observation: One evaluated observation.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: MaterializedArray,
        deterministic: Bool = true
    ) throws -> MaterializedArray {
        inferenceAction(
            observation: try policyInput(observation, for: policy.observationSpace),
            deterministic: deterministic
        ).materialized()
    }
}

extension SAC {
    /// Selects an action from a typed tensor observation.
    ///
    /// - Parameters:
    ///   - observation: The typed float observation.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected typed policy action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: TensorValue<Float>,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        try act(observation: observation.elements, deterministic: deterministic)
    }

    /// Selects an action for an ``Env`` observation.
    ///
    /// A materialized array is evaluated and immutable, so it can cross into the agent without a
    /// copy, and it keeps its shape and dtype. The result can be passed to ``Env/step(_:)``.
    ///
    /// ```swift
    /// let action = try await agent.act(observation: reset.obs.materialized())
    /// let step = try env.step(action)
    /// ```
    ///
    /// - Parameters:
    ///   - observation: One evaluated observation.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: MaterializedArray,
        deterministic: Bool = true
    ) throws -> MaterializedArray {
        inferenceAction(
            observation: try policyInput(observation, for: policy.observationSpace),
            deterministic: deterministic
        ).materialized()
    }
}

extension TD3 {
    /// Selects an action from a typed tensor observation.
    ///
    /// - Parameters:
    ///   - observation: The typed float observation.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected typed policy action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: TensorValue<Float>,
        deterministic: Bool = true
    ) throws -> PolicyAction {
        try act(observation: observation.elements, deterministic: deterministic)
    }

    /// Selects an action for an ``Env`` observation.
    ///
    /// A materialized array is evaluated and immutable, so it can cross into the agent without a
    /// copy, and it keeps its shape and dtype. The result can be passed to ``Env/step(_:)``.
    ///
    /// ```swift
    /// let action = try await agent.act(observation: reset.obs.materialized())
    /// let step = try env.step(action)
    /// ```
    ///
    /// - Parameters:
    ///   - observation: One evaluated observation.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The selected action.
    /// - Throws: ``GymnazoError/invalidState(_:)`` when the observation does not fit the observation
    ///   space.
    public func act(
        observation: MaterializedArray,
        deterministic: Bool = true
    ) throws -> MaterializedArray {
        inferenceAction(
            observation: try policyInput(observation, for: policy.observationSpace),
            deterministic: deterministic
        ).materialized()
    }
}

extension PolicyAction {
    /// The policy action as a type-erased space value.
    public var spaceValue: SpaceValue {
        switch self {
        case .discrete(let value):
            return .discrete(value)
        case .multiDiscrete(let values):
            return .multiDiscrete(values)
        case .multiBinary(let values):
            return .multiBinary(values)
        case .continuous(let values):
            return .continuous(values, shape: [values.count])
        }
    }
}

/// Converts a policy action into an environment-specific typed action.
public protocol PolicyActionValue: Sendable {
    /// Converts a policy action into the conforming action type.
    ///
    /// - Parameter action: The policy action to convert.
    /// - Returns: The conforming environment action.
    /// - Throws: If the policy action case does not match the conforming type.
    static func policyValue(from action: PolicyAction) throws -> Self
}

extension Int: PolicyActionValue {
    /// Extracts a discrete policy action.
    ///
    /// - Parameter action: The policy action to convert.
    /// - Returns: The discrete action value.
    /// - Throws: If action is not discrete.
    public static func policyValue(from action: PolicyAction) throws -> Int {
        guard case .discrete(let value) = action else {
            throw GymnazoError.invalidActionType(
                expected: "discrete",
                actual: String(describing: action)
            )
        }
        return value
    }
}

extension TensorValue<Float>: PolicyActionValue {
    /// Extracts a continuous policy action as a flat tensor.
    ///
    /// - Parameter action: The policy action to convert.
    /// - Returns: The continuous action as a one-dimensional tensor.
    /// - Throws: If action is not continuous or tensor construction fails.
    public static func policyValue(
        from action: PolicyAction
    ) throws -> TensorValue<Float> {
        guard case .continuous(let values) = action else {
            throw GymnazoError.invalidActionType(
                expected: "continuous",
                actual: String(describing: action)
            )
        }
        return try TensorValue(values, shape: [values.count])
    }
}

extension ValueCollectionSession
where
    Environment.Observation == TensorValue<Float>,
    Environment.Action: PolicyActionValue
{
    /// Collects transitions by asking a policy for each observation batch.
    ///
    /// - Parameters:
    ///   - steps: Number of vector frames to collect.
    ///   - seed: Optional deterministic reset seed.
    ///   - policy: Batched policy callback returning one action per slot.
    /// - Returns: The typed collection result.
    /// - Throws: If the policy returns the wrong action count or collection fails.
    public func collectPolicy(
        steps: Int,
        seed: UInt64? = nil,
        policy: @escaping @Sendable ([TensorValue<Float>]) async throws -> [PolicyAction]
    ) async throws -> ValueCollection<TensorValue<Float>, Environment.Action> {
        try await collect(steps: steps, seed: seed) { observations in
            let actions = try await policy(observations)
            guard actions.count == observations.count else {
                throw GymnazoError.vectorEnvActionCountMismatch(
                    expected: observations.count,
                    actual: actions.count
                )
            }
            return try actions.map(Environment.Action.policyValue)
        }
    }
}

extension DQN {
    /// Collects typed transitions with DQN actions.
    ///
    /// The actions follow the environments' action masks, unless ``DQNConfig/usesActionMasks`` is off.
    ///
    /// - Parameters:
    ///   - session: Exclusive typed collection session.
    ///   - steps: Number of vector frames to collect.
    ///   - seed: Optional deterministic reset seed.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The collected tensor observations and integer actions.
    /// - Throws: If collection or policy inference fails.
    public func collect<Environment: ValueEnvironment>(
        from session: ValueCollectionSession<Environment>,
        steps: Int,
        seed: UInt64? = nil,
        deterministic: Bool = false
    ) async throws -> ValueCollection<TensorValue<Float>, Int>
    where
        Environment.Observation == TensorValue<Float>,
        Environment.Action == Int
    {
        try await session.collect(
            steps: steps, seed: seed, maskedActionCount: maskedActionCount
        ) { observations, actionMasks in
            try await self.act(
                observations: observations, actionMasks: actionMasks, deterministic: deterministic
            ).map(Int.policyValue)
        }
    }
}

extension PPO {
    /// Collects typed transitions with PPO actions.
    ///
    /// - Parameters:
    ///   - session: Exclusive typed collection session.
    ///   - steps: Number of vector frames to collect.
    ///   - seed: Optional deterministic reset seed.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The collected tensor observations and typed actions.
    /// - Throws: If collection or policy inference fails.
    public func collect<Environment: ValueEnvironment>(
        from session: ValueCollectionSession<Environment>,
        steps: Int,
        seed: UInt64? = nil,
        deterministic: Bool = false
    ) async throws -> ValueCollection<TensorValue<Float>, Environment.Action>
    where
        Environment.Observation == TensorValue<Float>,
        Environment.Action: PolicyActionValue
    {
        try await session.collectPolicy(steps: steps, seed: seed) { observations in
            try await self.act(observations: observations, deterministic: deterministic)
        }
    }
}

extension SAC {
    /// Collects typed transitions with SAC actions.
    ///
    /// - Parameters:
    ///   - session: Exclusive typed collection session.
    ///   - steps: Number of vector frames to collect.
    ///   - seed: Optional deterministic reset seed.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The collected tensor observations and continuous actions.
    /// - Throws: If collection or policy inference fails.
    public func collect<Environment: ValueEnvironment>(
        from session: ValueCollectionSession<Environment>,
        steps: Int,
        seed: UInt64? = nil,
        deterministic: Bool = false
    ) async throws -> ValueCollection<TensorValue<Float>, TensorValue<Float>>
    where
        Environment.Observation == TensorValue<Float>,
        Environment.Action == TensorValue<Float>
    {
        try await session.collectPolicy(steps: steps, seed: seed) { observations in
            try await self.act(observations: observations, deterministic: deterministic)
        }
    }
}

extension TD3 {
    /// Collects typed transitions with TD3 actions.
    ///
    /// - Parameters:
    ///   - session: Exclusive typed collection session.
    ///   - steps: Number of vector frames to collect.
    ///   - seed: Optional deterministic reset seed.
    ///   - deterministic: Whether to disable policy sampling.
    /// - Returns: The collected tensor observations and continuous actions.
    /// - Throws: If collection or policy inference fails.
    public func collect<Environment: ValueEnvironment>(
        from session: ValueCollectionSession<Environment>,
        steps: Int,
        seed: UInt64? = nil,
        deterministic: Bool = false
    ) async throws -> ValueCollection<TensorValue<Float>, TensorValue<Float>>
    where
        Environment.Observation == TensorValue<Float>,
        Environment.Action == TensorValue<Float>
    {
        try await session.collectPolicy(steps: steps, seed: seed) { observations in
            try await self.act(observations: observations, deterministic: deterministic)
        }
    }
}
