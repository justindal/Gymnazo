import MLX

/// A vector environment with `async` step and reset entry points.
///
/// It steps its sub-environments in slot order like ``SyncVectorEnv``, which stores them, and
/// adds ``stepAsync(_:)`` and ``resetAsync(seed:options:)`` for callers that work in `async` code.
@MainActor
public final class AsyncVectorEnv: VectorEnv {
    private let storage: SyncVectorEnv

    public var numEnvs: Int { storage.numEnvs }
    public var singleObservationSpace: any Space { storage.singleObservationSpace }
    public var singleActionSpace: any Space { storage.singleActionSpace }
    public var observationSpace: any Space { storage.observationSpace }
    public var actionSpace: any Space { storage.actionSpace }
    public var spec: EnvSpec? {
        get { storage.spec }
        set { storage.spec = newValue }
    }
    public var renderMode: RenderMode? { storage.renderMode }
    public var autoresetMode: AutoresetMode { storage.autoresetMode }
    public var closed: Bool { storage.closed }

    /// Creates a vector environment from factory closures, one per sub-environment.
    ///
    /// - Parameters:
    ///   - envFns: Closures that each create one sub-environment.
    ///   - copyObservations: Whether returned observation batches are copies.
    ///   - autoresetMode: When finished sub-environments are reset.
    /// - Throws: ``GymnazoError`` when the sub-environments have incompatible spaces.
    public init(
        envFns: [() -> any Env],
        copyObservations: Bool = true,
        autoresetMode: AutoresetMode = .nextStep
    ) throws {
        storage = try SyncVectorEnv(
            envFns: envFns,
            copyObservations: copyObservations,
            autoresetMode: autoresetMode
        )
    }

    /// Creates a vector environment from existing environments.
    ///
    /// - Parameters:
    ///   - envs: The sub-environments.
    ///   - copyObservations: Whether returned observation batches are copies.
    ///   - autoresetMode: When finished sub-environments are reset.
    /// - Throws: ``GymnazoError`` when the sub-environments have incompatible spaces.
    public convenience init(
        envs: [any Env],
        copyObservations: Bool = true,
        autoresetMode: AutoresetMode = .nextStep
    ) throws {
        try self.init(
            envFns: envs.map { environment in { environment } },
            copyObservations: copyObservations,
            autoresetMode: autoresetMode
        )
    }

    public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
        try storage.step(actions)
    }

    public func reset(seed: UInt64? = nil, options: EnvOptions? = nil) throws -> VectorResetResult {
        try storage.reset(seed: seed, options: options)
    }

    /// Steps every sub-environment with its action.
    public func stepAsync(_ actions: [MLXArray]) async throws -> VectorStepResult {
        try step(actions)
    }

    /// Resets every sub-environment.
    public func resetAsync(seed: UInt64? = nil, options: EnvOptions? = nil)
        async throws -> VectorResetResult
    {
        try reset(seed: seed, options: options)
    }

    public func render() throws -> [RenderOutput?] {
        try storage.render()
    }

    public func call<Result>(_ body: (inout any Env) throws -> Result) throws -> [Result] {
        try storage.call(body)
    }

    public func close() {
        storage.close()
    }
}
