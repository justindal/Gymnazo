import MLX

/// The copies of an environment that an agent trains on together.
///
/// The agent's actor owns the copies, so every call runs on the actor it is given.
protocol TrainingVector {
    var count: Int { get }

    /// Returns one observation per copy, with a leading dimension.
    mutating func reset(
        seed: UInt64?, isolation: isolated (any Actor)?
    ) async throws -> MLXArray

    /// Steps every copy and resets those whose episode ended.
    mutating func step(
        _ actions: [PolicyAction], isolation: isolated (any Actor)?
    ) async throws -> TrainingFrame

    mutating func close(isolation: isolated (any Actor)?) async
}

/// What one step of every copy returned.
struct TrainingFrame {
    /// The observations to act on next. A copy whose episode ended is already reset.
    let observations: MLXArray
    /// The observations that the actions led to, including the last ones of ended episodes.
    let nextObservations: MLXArray
    let rewards: [Double]
    let terminations: [Bool]
    let truncations: [Bool]

    var dones: [Bool] { zip(terminations, truncations).map { $0 || $1 } }
}

/// Copies of a typed environment.
struct TypedTrainingVector<Environment: ValueEnvironment>: TrainingVector
where Environment.Observation == TensorValue<Float>, Environment.Action: PolicyActionValue {
    private var environments: SyncValueVectorEnvironment<Environment>
    private let space: any Space

    /// - Parameter space: The observation space of the agent.
    init(_ environments: [Environment], space: any Space) throws {
        self.environments = try SyncValueVectorEnvironment(
            environments: environments, autoresetMode: .sameStep)
        self.space = space
    }

    var count: Int { environments.numEnvs }

    mutating func reset(
        seed: UInt64?, isolation: isolated (any Actor)?
    ) async throws -> MLXArray {
        try encode(environments.reset(seed: seed).observations)
    }

    mutating func step(
        _ actions: [PolicyAction], isolation: isolated (any Actor)?
    ) async throws -> TrainingFrame {
        try TrainingFrame(
            environments.step(actions.map(Environment.Action.policyValue)), encode: encode)
    }

    mutating func close(isolation: isolated (any Actor)?) async {
        environments.close()
    }

    private func encode(_ observations: [TensorValue<Float>]) throws -> MLXArray {
        guard observations.allSatisfy({ $0.shape == space.shape }) else {
            throw GymnazoError.invalidState(
                "Training observations must match the policy observation shape.")
        }
        return try policyInput(observations, for: space)
    }
}

/// Copies of an environment from `Gymnazo.makeValue`.
struct ErasedTrainingVector: TrainingVector {
    private let environments: AnyValueVectorEnvironment
    private let space: any Space

    /// - Parameter space: The observation space of the agent.
    init(_ environments: [AnyValueEnvironment], space: any Space) throws {
        self.environments = try AnyValueVectorEnvironment(
            environments: environments, mode: .sync, autoresetMode: .sameStep)
        self.space = space
    }

    var count: Int { environments.numEnvs }

    mutating func reset(
        seed: UInt64?, isolation: isolated (any Actor)?
    ) async throws -> MLXArray {
        try encode(try await environments.reset(seed: seed).observations)
    }

    mutating func step(
        _ actions: [PolicyAction], isolation: isolated (any Actor)?
    ) async throws -> TrainingFrame {
        let actions = try actions.map { try SpaceValue($0, in: environments.actionSpace.erased) }
        return try TrainingFrame(try await environments.step(actions), encode: encode)
    }

    mutating func close(isolation: isolated (any Actor)?) async {
        // Closing only throws while a step is running, and this is the only caller.
        try? await environments.close()
    }

    private func encode(_ observations: [SpaceValue]) throws -> MLXArray {
        let batch = try policyInput(observations.map(Self.tensor), for: space)
        return batch.dtype == space.dtype ? batch : batch.asType(space.dtype ?? .float32)
    }

    private static func tensor(_ observation: SpaceValue) throws -> TensorValue<Float> {
        switch observation {
        case .floatTensor(let tensor): return tensor
        case .discrete(let value): return try TensorValue([Float(value)], shape: [1])
        case .intTensor(let tensor):
            return try TensorValue(tensor.elements.map(Float.init), shape: tensor.shape)
        case .boolTensor(let tensor):
            return try TensorValue(tensor.elements.map { $0 ? 1 : 0 }, shape: tensor.shape)
        default:
            throw GymnazoError.invalidObservationType(
                expected: "one array of numbers", actual: String(describing: observation))
        }
    }
}

/// Copies of an ``Env``.
struct EnvTrainingVector: TrainingVector {
    private var environments: [any Env]
    private let space: any Space

    /// - Parameter space: The observation space of the agent.
    init(_ environments: [any Env], space: any Space) {
        self.environments = environments
        self.space = space
    }

    var count: Int { environments.count }

    mutating func reset(
        seed: UInt64?, isolation: isolated (any Actor)?
    ) async throws -> MLXArray {
        try stack(
            environments.indices.map { index in
                try environments[index].reset(
                    seed: seed.map { $0 &+ UInt64(index) }, options: nil
                ).obs
            })
    }

    mutating func step(
        _ actions: [PolicyAction], isolation: isolated (any Actor)?
    ) async throws -> TrainingFrame {
        let steps = try zip(environments.indices, actions).map { index, action in
            let action = MLXArray(action, in: environments[index].actionSpace)
            return try environments[index].step(action)
        }
        let nextObservations = try stack(steps.map(\.obs))
        var observations = nextObservations
        if steps.contains(where: { $0.terminated || $0.truncated }) {
            observations = try stack(
                steps.enumerated().map { index, step in
                    guard step.terminated || step.truncated else { return step.obs }
                    return try environments[index].reset().obs
                })
        }
        return TrainingFrame(
            observations: observations, nextObservations: nextObservations,
            rewards: steps.map(\.reward), terminations: steps.map(\.terminated),
            truncations: steps.map(\.truncated))
    }

    mutating func close(isolation: isolated (any Actor)?) async {
        for index in environments.indices { environments[index].close() }
    }

    private func stack(_ observations: [MLXArray]) throws -> MLXArray {
        MLX.stacked(try observations.map { try policyInput($0, for: space) }, stream: .cpu)
    }
}

extension TrainingFrame {
    fileprivate init<Observation: Sendable>(
        _ step: ValueVectorStep<Observation>, encode: ([Observation]) throws -> MLXArray
    ) throws {
        let final = zip(step.finalObservations, step.observations).map { $0 ?? $1 }
        let nextObservations = try encode(final)
        let hasReset = step.finalObservations.contains { $0 != nil }
        self.init(
            observations: hasReset ? try encode(step.observations) : nextObservations,
            nextObservations: nextObservations, rewards: step.rewards,
            terminations: step.terminations, truncations: step.truncations)
    }
}

extension SpaceValue {
    /// The action in the form that `space` decodes.
    fileprivate init(_ action: PolicyAction, in space: any ValueSpace) throws {
        switch (action, space) {
        case (.continuous(let values), let space as BoxValueSpace):
            self = .floatTensor(try TensorValue(values, shape: space.shape))
        case (.multiDiscrete(let values), let space as MultiDiscreteValueSpace):
            self = .intTensor(try TensorValue(values, shape: space.shape))
        case (.multiBinary(let values), let space as MultiBinaryValueSpace):
            self = .boolTensor(try TensorValue(values, shape: space.shape))
        default:
            self = action.spaceValue
        }
    }
}

extension MLXArray {
    /// The action in the shape that ``Env/step(_:)`` takes.
    fileprivate convenience init(_ action: PolicyAction, in space: any Space) {
        switch action {
        case .discrete(let value):
            self.init([Int32(value)])
        case .multiDiscrete(let values):
            self.init(values.map(Int32.init), space.shape ?? [values.count])
        case .multiBinary(let values):
            self.init(values.map { $0 ? Int32(1) : 0 }, space.shape ?? [values.count])
        case .continuous(let values):
            self.init(values, space.shape ?? [values.count])
        }
    }
}
