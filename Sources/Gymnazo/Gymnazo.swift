struct WrapperConfig: Sendable {
    let applyPassiveChecker: Bool
    let enforceOrder: Bool
    let disableRenderOrderEnforcing: Bool
    let maxEpisodeSteps: Int?
    let recordEpisodeStatistics: Bool
    let recordBufferLength: Int
    let recordStatsKey: String
    let autoreset: Bool
}

/// The store of registered environment specs that the ``Gymnazo`` `make` functions read.
///
/// The bundled environments register themselves the first time the registry is read.
/// Most code uses the static ``Gymnazo`` functions, which forward to ``shared``.
public actor GymnazoRegistry {
    /// The registry used by the static ``Gymnazo`` functions.
    public static let shared = GymnazoRegistry()

    private var registry: [String: EnvSpec] = [:]
    private var didInitialize = false

    /// Creates a registry that holds the bundled environments.
    public init() {}

    /// The registry of all available environments.
    public func envSpecs() -> [String: EnvSpec] {
        ensureInitialized()
        return registry
    }

    /// The registered environment identifiers.
    public func ids() -> [String] {
        ensureInitialized()
        return registry.keys.sorted()
    }

    /// Registers a new environment with the given ID and entry point.
    ///
    /// - Parameters:
    ///   - id: The unique identifier for the environment (e.g., "CartPole").
    ///   - displayName: Human-readable name for UI display.
    ///   - description: Description of the environment.
    ///   - category: Environment category for grouping.
    ///   - metadata: Optional rendering metadata.
    ///   - entryPoint: A closure that creates the environment from options.
    ///   - maxEpisodeSteps: Optional maximum steps per episode.
    ///   - rewardThreshold: Optional reward threshold for solving the environment.
    ///   - nondeterministic: Whether the environment is nondeterministic.
    ///   - autoreset: Whether `make` wraps the environment in ``AutoReset`` by default.
    ///   - options: Default creation options, merged under the caller's options in `make`.
    public func register(
        id: String,
        displayName: String? = nil,
        description: String? = nil,
        category: EnvCategory? = nil,
        metadata: EnvMetadata? = nil,
        entryPoint: @escaping @Sendable (EnvOptions) throws -> any Env,
        maxEpisodeSteps: Int? = nil,
        rewardThreshold: Double? = nil,
        nondeterministic: Bool = false,
        autoreset: Bool = false,
        options: EnvOptions = [:]
    ) {
        let spec = EnvSpec(
            id: id,
            entryPoint: entryPoint,
            displayName: displayName,
            description: description,
            category: category,
            metadata: metadata,
            rewardThreshold: rewardThreshold,
            nondeterministic: nondeterministic,
            maxEpisodeSteps: maxEpisodeSteps,
            autoreset: autoreset,
            options: options
        )
        registry[id] = spec
    }

    /// Registers a fully formed spec under its id, replacing any existing entry.
    func register(_ spec: EnvSpec) {
        registry[spec.id] = spec
    }

    /// Returns true if an environment is registered for the given ID.
    public func isRegistered(_ id: String) -> Bool {
        ensureInitialized()
        return registry[id] != nil
    }

    func ensureInitialized() {
        guard !didInitialize else { return }
        didInitialize = true
        registerDefaultEnvironments()
    }

    func spec(for id: String) -> EnvSpec? {
        registry[id]
    }

}

/// Gymnazo API entry points.
public enum Gymnazo {
    /// The registry of all available environments.
    public static func registry() async -> [String: EnvSpec] {
        await GymnazoRegistry.shared.envSpecs()
    }

    /// The registered environment identifiers.
    public static func ids() async -> [String] {
        await GymnazoRegistry.shared.ids()
    }

    /// Returns true if an environment is registered for the given ID.
    public static func isRegistered(_ id: String) async -> Bool {
        await GymnazoRegistry.shared.isRegistered(id)
    }

    /// Registers a new environment with the given ID and entry point.
    ///
    /// - Parameters:
    ///   - id: The unique identifier for the environment (e.g., "CartPole").
    ///   - displayName: Human-readable name for UI display.
    ///   - description: Description of the environment.
    ///   - category: Environment category for grouping.
    ///   - metadata: Optional rendering metadata.
    ///   - entryPoint: A closure that creates the environment from options.
    ///   - maxEpisodeSteps: Optional maximum steps per episode.
    ///   - rewardThreshold: Optional reward threshold for solving the environment.
    ///   - nondeterministic: Whether the environment is nondeterministic.
    ///   - autoreset: Whether `make` wraps the environment in ``AutoReset`` by default.
    ///   - options: Default creation options, merged under the caller's options in `make`.
    public static func register(
        id: String,
        displayName: String? = nil,
        description: String? = nil,
        category: EnvCategory? = nil,
        metadata: EnvMetadata? = nil,
        entryPoint: @escaping @Sendable (EnvOptions) throws -> any Env,
        maxEpisodeSteps: Int? = nil,
        rewardThreshold: Double? = nil,
        nondeterministic: Bool = false,
        autoreset: Bool = false,
        options: EnvOptions = [:]
    ) async {
        await GymnazoRegistry.shared.register(
            id: id,
            displayName: displayName,
            description: description,
            category: category,
            metadata: metadata,
            entryPoint: entryPoint,
            maxEpisodeSteps: maxEpisodeSteps,
            rewardThreshold: rewardThreshold,
            nondeterministic: nondeterministic,
            autoreset: autoreset,
            options: options
        )
    }

    /// Creates an environment instance from the registry.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - autoreset: Wrap the environment in ``AutoReset``. Defaults to the spec's `autoreset`.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - options: Additional options passed to the environment.
    /// - Returns: The created environment instance.
    public static func make(
        _ id: String,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        autoreset: Bool? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        options: EnvOptions = [:]
    ) async throws -> any Env {
        try await GymnazoRegistry.shared.make(
            id,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            autoreset: autoreset,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            options: options
        )
    }

    /// Creates an environment instance from an EnvSpec.
    ///
    /// - Parameters:
    ///   - spec: The environment specification.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - autoreset: Wrap the environment in ``AutoReset``. Defaults to the spec's `autoreset`.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - options: Additional options passed to the environment.
    /// - Returns: The created environment instance.
    public static func make(
        _ spec: EnvSpec,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        autoreset: Bool? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        options: EnvOptions = [:]
    ) async throws -> any Env {
        try await GymnazoRegistry.shared.make(
            spec,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            autoreset: autoreset,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            options: options
        )
    }

    /// Creates a vectorized environment with multiple sub-environments.
    ///
    /// This is the vector environment equivalent of `make()`. It creates a `SyncVectorEnv`
    /// that manages multiple instances of the specified environment.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - numEnvs: The number of sub-environments to create.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    ///   - options: Additional options passed to each environment.
    /// - Returns: A `SyncVectorEnv` managing the created sub-environments.
    @MainActor
    public static func makeVec(
        _ id: String,
        numEnvs: Int,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        autoresetMode: AutoresetMode = .nextStep,
        options: EnvOptions = [:]
    ) async throws -> SyncVectorEnv {
        try await GymnazoRegistry.shared.makeVec(
            id,
            numEnvs: numEnvs,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            autoresetMode: autoresetMode,
            options: options
        )
    }

    /// Creates a vectorized environment from an array of environment factory functions.
    ///
    /// This provides more flexibility than `makeVec(_:numEnvs:)` by allowing
    /// different configurations for each sub-environment.
    ///
    /// - Parameters:
    ///   - envFns: Array of closures that create environments.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    /// - Returns: A `SyncVectorEnv` managing the created sub-environments.
    @MainActor
    public static func makeVec(
        envFns: [() -> any Env],
        autoresetMode: AutoresetMode = .nextStep
    ) async throws -> SyncVectorEnv {
        try await GymnazoRegistry.shared.makeVec(
            envFns: envFns,
            autoresetMode: autoresetMode
        )
    }

    /// Creates a vectorized environment with multiple sub-environments.
    ///
    /// This is an enhanced version of `makeVec` that supports both synchronous and
    /// asynchronous vectorization modes.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - numEnvs: The number of sub-environments to create.
    ///   - vectorizationMode: The vectorization mode (`.sync` or `.async`). Default is `.sync`.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    ///   - options: Additional options passed to each environment.
    /// - Returns: A `VectorEnv` managing the created sub-environments.
    @MainActor
    public static func makeVec(
        _ id: String,
        numEnvs: Int,
        vectorizationMode: VectorizationMode = .sync,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        autoresetMode: AutoresetMode = .nextStep,
        options: EnvOptions = [:]
    ) async throws -> any VectorEnv {
        try await GymnazoRegistry.shared.makeVec(
            id,
            numEnvs: numEnvs,
            vectorizationMode: vectorizationMode,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            autoresetMode: autoresetMode,
            options: options
        )
    }

    /// Creates an asynchronous vectorized environment with multiple sub-environments.
    ///
    /// This creates an `AsyncVectorEnv` that can run environment operations in parallel
    /// using Swift Concurrency.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - numEnvs: The number of sub-environments to create.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    ///   - options: Additional options passed to each environment.
    /// - Returns: An `AsyncVectorEnv` managing the created sub-environments.
    @MainActor
    public static func makeVecAsync(
        _ id: String,
        numEnvs: Int,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        autoresetMode: AutoresetMode = .nextStep,
        options: EnvOptions = [:]
    ) async throws -> AsyncVectorEnv {
        try await GymnazoRegistry.shared.makeVecAsync(
            id,
            numEnvs: numEnvs,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            autoresetMode: autoresetMode,
            options: options
        )
    }

    /// Creates an asynchronous vectorized environment from an array of environment factory functions.
    ///
    /// This provides more flexibility than `makeVecAsync(_:numEnvs:)` by allowing
    /// different configurations for each sub-environment.
    ///
    /// - Parameters:
    ///   - envFns: Array of closures that create environments.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    /// - Returns: An `AsyncVectorEnv` managing the created sub-environments.
    @MainActor
    public static func makeVecAsync(
        envFns: [() -> any Env],
        autoresetMode: AutoresetMode = .nextStep
    ) async throws -> AsyncVectorEnv {
        try await GymnazoRegistry.shared.makeVecAsync(
            envFns: envFns,
            autoresetMode: autoresetMode
        )
    }
}

/// Vectorization mode for vector environments.
public enum VectorizationMode: String, Sendable {
    /// Synchronous execution - environments run sequentially.
    case sync
    /// Asynchronous execution - environments run in parallel using Swift Concurrency.
    case async
}

extension GymnazoRegistry {
    /// Creates an environment instance from the registry.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - autoreset: Wrap the environment in ``AutoReset``. Defaults to the spec's `autoreset`.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - options: Additional options passed to the environment.
    /// - Returns: The created environment instance.
    public nonisolated func make(
        _ id: String,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        autoreset: Bool? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        options: EnvOptions = [:]
    ) async throws -> any Env {
        await ensureInitialized()
        guard let spec = await spec(for: id) else {
            throw GymnazoError.unregisteredEnvironment(id: id)
        }
        return try await make(
            spec,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            autoreset: autoreset,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            options: options
        )
    }

    /// Creates an environment instance from an EnvSpec.
    ///
    /// - Parameters:
    ///   - spec: The environment specification.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - autoreset: Wrap the environment in ``AutoReset``. Defaults to the spec's `autoreset`.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - options: Additional options passed to the environment.
    /// - Returns: The created environment instance.
    public nonisolated func make(
        _ spec: EnvSpec,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        autoreset: Bool? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        options: EnvOptions = [:]
    ) async throws -> any Env {
        await ensureInitialized()
        return try buildEnv(
            spec: spec,
            renderMode: renderMode,
            maxEpisodeSteps: maxEpisodeSteps,
            autoreset: autoreset,
            disableEnvChecker: disableEnvChecker,
            disableRenderOrderEnforcing: disableRenderOrderEnforcing,
            recordEpisodeStatistics: recordEpisodeStatistics,
            recordBufferLength: recordBufferLength,
            recordStatsKey: recordStatsKey,
            options: options
        )
    }

    /// Creates a vectorized environment with multiple sub-environments.
    ///
    /// This is the vector environment equivalent of `make()`. It creates a `SyncVectorEnv`
    /// that manages multiple instances of the specified environment.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - numEnvs: The number of sub-environments to create.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    ///   - options: Additional options passed to each environment.
    /// - Returns: A `SyncVectorEnv` managing the created sub-environments.
    @MainActor
    public func makeVec(
        _ id: String,
        numEnvs: Int,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        autoresetMode: AutoresetMode = .nextStep,
        options: EnvOptions = [:]
    ) async throws -> SyncVectorEnv {
        guard numEnvs > 0 else {
            throw GymnazoError.invalidNumEnvs(numEnvs)
        }
        await ensureInitialized()
        guard let spec = await spec(for: id) else {
            throw GymnazoError.unregisteredEnvironment(id: id)
        }

        let envs: [any Env] = try (0..<numEnvs).map { _ in
            try buildEnv(
                spec: spec,
                renderMode: renderMode,
                maxEpisodeSteps: maxEpisodeSteps,
                autoreset: false,
                disableEnvChecker: disableEnvChecker,
                disableRenderOrderEnforcing: disableRenderOrderEnforcing,
                recordEpisodeStatistics: recordEpisodeStatistics,
                recordBufferLength: recordBufferLength,
                recordStatsKey: recordStatsKey,
                options: options
            )
        }

        let vectorEnv = try SyncVectorEnv(
            envs: envs,
            copyObservations: true,
            autoresetMode: autoresetMode
        )

        vectorEnv.spec = spec

        return vectorEnv
    }

    /// Creates a vectorized environment from an array of environment factory functions.
    ///
    /// This provides more flexibility than `makeVec(_:numEnvs:)` by allowing
    /// different configurations for each sub-environment.
    ///
    /// - Parameters:
    ///   - envFns: Array of closures that create environments.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    /// - Returns: A `SyncVectorEnv` managing the created sub-environments.
    @MainActor
    public func makeVec(
        envFns: [() -> any Env],
        autoresetMode: AutoresetMode = .nextStep
    ) async throws -> SyncVectorEnv {
        try SyncVectorEnv(
            envFns: envFns,
            copyObservations: true,
            autoresetMode: autoresetMode
        )
    }

    /// Creates a vectorized environment with multiple sub-environments.
    ///
    /// This is an enhanced version of `makeVec` that supports both synchronous and
    /// asynchronous vectorization modes.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - numEnvs: The number of sub-environments to create.
    ///   - vectorizationMode: The vectorization mode (`.sync` or `.async`). Default is `.sync`.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    ///   - options: Additional options passed to each environment.
    /// - Returns: A `VectorEnv` managing the created sub-environments.
    @MainActor
    public func makeVec(
        _ id: String,
        numEnvs: Int,
        vectorizationMode: VectorizationMode = .sync,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        autoresetMode: AutoresetMode = .nextStep,
        options: EnvOptions = [:]
    ) async throws -> any VectorEnv {
        switch vectorizationMode {
        case .sync:
            return try await makeVec(
                id,
                numEnvs: numEnvs,
                renderMode: renderMode,
                maxEpisodeSteps: maxEpisodeSteps,
                disableEnvChecker: disableEnvChecker,
                disableRenderOrderEnforcing: disableRenderOrderEnforcing,
                recordEpisodeStatistics: recordEpisodeStatistics,
                recordBufferLength: recordBufferLength,
                recordStatsKey: recordStatsKey,
                autoresetMode: autoresetMode,
                options: options
            )
        case .async:
            return try await makeVecAsync(
                id,
                numEnvs: numEnvs,
                renderMode: renderMode,
                maxEpisodeSteps: maxEpisodeSteps,
                disableEnvChecker: disableEnvChecker,
                disableRenderOrderEnforcing: disableRenderOrderEnforcing,
                recordEpisodeStatistics: recordEpisodeStatistics,
                recordBufferLength: recordBufferLength,
                recordStatsKey: recordStatsKey,
                autoresetMode: autoresetMode,
                options: options
            )
        }
    }

    /// Creates an asynchronous vectorized environment with multiple sub-environments.
    ///
    /// This creates an `AsyncVectorEnv` that can run environment operations in parallel
    /// using Swift Concurrency.
    ///
    /// - Parameters:
    ///   - id: The environment ID (e.g., "CartPole", "FrozenLake").
    ///   - numEnvs: The number of sub-environments to create.
    ///   - renderMode: The render mode, passed to the environment as `render_mode`.
    ///   - maxEpisodeSteps: Override the default max steps per episode.
    ///   - disableEnvChecker: Disable the passive environment checker.
    ///   - disableRenderOrderEnforcing: Disable render order enforcement.
    ///   - recordEpisodeStatistics: Whether to record episode statistics.
    ///   - recordBufferLength: Buffer length for statistics recording.
    ///   - recordStatsKey: Key for statistics in the info dict.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    ///   - options: Additional options passed to each environment.
    /// - Returns: An `AsyncVectorEnv` managing the created sub-environments.
    @MainActor
    public func makeVecAsync(
        _ id: String,
        numEnvs: Int,
        renderMode: RenderMode? = nil,
        maxEpisodeSteps: Int? = nil,
        disableEnvChecker: Bool? = nil,
        disableRenderOrderEnforcing: Bool = false,
        recordEpisodeStatistics: Bool = false,
        recordBufferLength: Int = 100,
        recordStatsKey: String = EnvInfoKey.episode,
        autoresetMode: AutoresetMode = .nextStep,
        options: EnvOptions = [:]
    ) async throws -> AsyncVectorEnv {
        guard numEnvs > 0 else {
            throw GymnazoError.invalidNumEnvs(numEnvs)
        }
        await ensureInitialized()
        guard let spec = await spec(for: id) else {
            throw GymnazoError.unregisteredEnvironment(id: id)
        }

        let envs = try (0..<numEnvs).map { _ in
            try buildEnv(
                spec: spec,
                renderMode: renderMode,
                maxEpisodeSteps: maxEpisodeSteps,
                autoreset: false,
                disableEnvChecker: disableEnvChecker,
                disableRenderOrderEnforcing: disableRenderOrderEnforcing,
                recordEpisodeStatistics: recordEpisodeStatistics,
                recordBufferLength: recordBufferLength,
                recordStatsKey: recordStatsKey,
                options: options
            )
        }

        let vectorEnv = try AsyncVectorEnv(
            envs: envs,
            copyObservations: true,
            autoresetMode: autoresetMode
        )

        vectorEnv.spec = spec

        return vectorEnv
    }

    /// Creates an asynchronous vectorized environment from an array of environment factory functions.
    ///
    /// This provides more flexibility than `makeVecAsync(_:numEnvs:)` by allowing
    /// different configurations for each sub-environment.
    ///
    /// - Parameters:
    ///   - envFns: Array of closures that create environments.
    ///   - autoresetMode: The autoreset mode for the vector environment. Default is `.nextStep`.
    /// - Returns: An `AsyncVectorEnv` managing the created sub-environments.
    @MainActor
    public func makeVecAsync(
        envFns: [() -> any Env],
        autoresetMode: AutoresetMode = .nextStep
    ) async throws -> AsyncVectorEnv {
        try AsyncVectorEnv(
            envFns: envFns,
            copyObservations: true,
            autoresetMode: autoresetMode
        )
    }
}

private func buildEnv(
    spec: EnvSpec,
    renderMode: RenderMode?,
    maxEpisodeSteps: Int?,
    autoreset: Bool?,
    disableEnvChecker: Bool?,
    disableRenderOrderEnforcing: Bool,
    recordEpisodeStatistics: Bool,
    recordBufferLength: Int,
    recordStatsKey: String,
    options: EnvOptions
) throws -> any Env {
    try requireMLX()
    guard recordBufferLength > 0 else {
        throw GymnazoError.invalidRecordBufferLength(recordBufferLength)
    }

    var finalOptions = spec.options
    finalOptions.storage.merge(options.storage) { _, new in new }

    if let renderMode {
        let supported = spec.metadata.renderModes
        guard supported.isEmpty || supported.contains(renderMode) else {
            throw GymnazoError.invalidConfiguration(
                "\(spec.id) does not support render mode \(renderMode.rawValue); "
                    + "supported modes: \(supported.map(\.rawValue).joined(separator: ", "))."
            )
        }
        finalOptions["render_mode"] = renderMode
    }

    let resolvedDisableChecker = disableEnvChecker ?? spec.disableEnvChecker
    let resolvedMaxSteps = maxEpisodeSteps ?? spec.maxEpisodeSteps
    let resolvedAutoreset = autoreset ?? spec.autoreset

    let config = WrapperConfig(
        applyPassiveChecker: !resolvedDisableChecker,
        enforceOrder: spec.orderEnforce,
        disableRenderOrderEnforcing: disableRenderOrderEnforcing,
        maxEpisodeSteps: resolvedMaxSteps,
        recordEpisodeStatistics: recordEpisodeStatistics,
        recordBufferLength: recordBufferLength,
        recordStatsKey: recordStatsKey,
        autoreset: resolvedAutoreset
    )

    // A list mode (`rgb_array_list`, `depth_array_list`) builds the environment with
    // its single-frame mode and collects frames with RenderCollection, as Gymnasium does.
    let requestedRenderMode = try EnvOptionParser.renderMode(finalOptions)
    let collectedRenderMode = requestedRenderMode?.collectedMode
    if let collectedRenderMode {
        finalOptions["render_mode"] = collectedRenderMode.rawValue
    }

    var env = try applyDefaultWrappers(
        env: try spec.entryPoint(finalOptions),
        config: config
    )

    if collectedRenderMode != nil, let requestedRenderMode {
        var collection = RenderCollection(env: env)
        collection.renderMode = requestedRenderMode
        env = collection
    }

    var appliedSpec = spec
    appliedSpec.maxEpisodeSteps = resolvedMaxSteps
    appliedSpec.disableEnvChecker = resolvedDisableChecker
    appliedSpec.autoreset = resolvedAutoreset
    appliedSpec.options = finalOptions
    if collectedRenderMode != nil, let requestedRenderMode {
        appliedSpec.options["render_mode"] = requestedRenderMode.rawValue
    }

    env.spec = appliedSpec

    if !appliedSpec.additionalWrappers.isEmpty {
        for wrapper in appliedSpec.additionalWrappers {
            env = try wrapper.entryPoint(env, wrapper.options)
            env.spec = appliedSpec
        }
    }

    return env
}

private func applyDefaultWrappers<E: Env>(
    env: E,
    config: WrapperConfig
) throws -> any Env {
    try applyPassiveChecker(env: env, config: config)
}

private func applyPassiveChecker<E: Env>(
    env: E,
    config: WrapperConfig
) throws -> any Env {
    if config.applyPassiveChecker {
        let wrapped = PassiveEnvChecker(env: env)
        return try applyOrderEnforcing(env: wrapped, config: config)
    }
    return try applyOrderEnforcing(env: env, config: config)
}

private func applyOrderEnforcing<E: Env>(
    env: E,
    config: WrapperConfig
) throws -> any Env {
    if config.enforceOrder {
        let wrapped = OrderEnforcing(
            env: env,
            disableRenderOrderEnforcing: config.disableRenderOrderEnforcing
        )
        return try applyTimeLimit(env: wrapped, config: config)
    }
    return try applyTimeLimit(env: env, config: config)
}

private func applyTimeLimit<E: Env>(
    env: E,
    config: WrapperConfig
) throws -> any Env {
    guard let steps = config.maxEpisodeSteps, steps != -1 else {
        return try applyRecordEpisodeStatistics(env: env, config: config)
    }

    let wrapped = try TimeLimit(env: env, maxEpisodeSteps: steps)
    return try applyRecordEpisodeStatistics(env: wrapped, config: config)
}

private func applyRecordEpisodeStatistics<E: Env>(
    env: E,
    config: WrapperConfig
) throws -> any Env {
    guard config.recordEpisodeStatistics else {
        return applyAutoReset(env: env, config: config)
    }

    let wrapped = try RecordEpisodeStatistics(
        env: env,
        bufferLength: config.recordBufferLength,
        statsKey: config.recordStatsKey
    )
    return applyAutoReset(env: wrapped, config: config)
}

private func applyAutoReset<E: Env>(
    env: E,
    config: WrapperConfig
) -> any Env {
    guard config.autoreset else { return env }
    return AutoReset(env: env, mode: .nextStep)
}
