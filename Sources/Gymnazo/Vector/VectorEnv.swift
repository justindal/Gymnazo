import MLX

/// Autoreset mode for vector environments.
///
/// Determines when and how sub-environments are reset after termination or truncation.
public enum AutoresetMode: String, Sendable {
    /// Reset happens on the step after termination/truncation.
    /// The final observation is stored in the info dict under "final_observation".
    case nextStep = "next_step"

    /// Reset happens immediately in the same step.
    /// The observation returned is from the new episode.
    case sameStep = "same_step"

    /// No automatic reset. User must handle resets manually.
    case disabled = "disabled"
}

/// Result type for vectorized environment step operations.
public struct VectorStepResult {
    /// Batched observations from all sub-environments with shape `[num_envs, ...obs_shape]`.
    public let observations: MLXArray

    /// Rewards from all sub-environments with shape `[num_envs]`.
    public let rewards: MLXArray

    /// Termination flags for all sub-environments with shape `[num_envs]`.
    public let terminations: MLXArray

    /// Truncation flags for all sub-environments with shape `[num_envs]`.
    public let truncations: MLXArray

    /// Per-environment info dictionaries.
    public let infos: [Info]

    /// Creates a step result.
    public init(
        observations: MLXArray,
        rewards: MLXArray,
        terminations: MLXArray,
        truncations: MLXArray,
        infos: [Info]
    ) {
        self.observations = observations
        self.rewards = rewards
        self.terminations = terminations
        self.truncations = truncations
        self.infos = infos
    }
}

/// Result type for vectorized environment reset operations.
public struct VectorResetResult {
    /// Batched observations from all sub-environments with shape `[num_envs, ...obs_shape]`.
    public let observations: MLXArray

    /// Per-environment info dictionaries.
    public let infos: [Info]

    /// Creates a reset result.
    public init(observations: MLXArray, infos: [Info]) {
        self.observations = observations
        self.infos = infos
    }
}

/// Protocol for vectorized environments that run multiple independent copies of
/// the same environment in parallel.
///
/// Vector environments provide a linear speed-up in steps taken per second by
/// sampling multiple sub-environments at the same time.
@MainActor
public protocol VectorEnv: AnyObject {
    /// The number of sub-environments in the vector environment.
    var numEnvs: Int { get }

    /// The observation space of a single sub-environment.
    var singleObservationSpace: any Space { get }

    /// The action space of a single sub-environment.
    var singleActionSpace: any Space { get }

    /// The batched observation space for all sub-environments.
    var observationSpace: any Space { get }

    /// The batched action space for all sub-environments.
    var actionSpace: any Space { get }

    /// The environment specification, if available.
    var spec: EnvSpec? { get set }

    /// The render mode for all sub-environments.
    var renderMode: RenderMode? { get }

    /// The autoreset mode used by this vector environment.
    var autoresetMode: AutoresetMode { get }

    /// Whether the vector environment has been closed.
    var closed: Bool { get }

    /// The innermost vector environment beneath any ``VectorWrapper`` layers.
    var unwrapped: any VectorEnv { get }

    /// Take an action for each parallel environment.
    ///
    /// - Parameter actions: Array of actions, one for each sub-environment.
    /// - Returns: Batched results containing observations, rewards, terminations, truncations, and infos.
    func step(_ actions: [MLXArray]) throws -> VectorStepResult

    /// Reset all parallel environments and return a batch of initial observations and info.
    ///
    /// - Parameters:
    ///   - seed: Optional seed for reproducibility. If an Int, seeds are `[seed, seed+1, ..., seed+n-1]`.
    ///   - options: Optional dictionary of reset options.
    /// - Returns: Batched observations and info from all sub-environments.
    func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult

    /// Renders every sub-environment, like Gymnasium's `VectorEnv.render()`.
    ///
    /// - Returns: One entry per sub-environment, in slot order. An entry is `nil` when that
    ///   sub-environment produced no frame, for example with no render mode or in `human` mode.
    /// - Throws: If the vector is closed or a sub-environment fails to render.
    func render() throws -> [RenderOutput?]

    /// Runs `body` on every sub-environment in slot order and collects the results,
    /// the Swift form of Gymnasium's `VectorEnv.call(name, *args, **kwargs)`.
    ///
    /// The closure receives each sub-environment as `inout`, so it can call mutating
    /// methods or change properties; the change is kept in the vector.
    ///
    /// ```swift
    /// let modes = try envs.call { $0.renderMode }
    /// try envs.call { env in _ = try env.reset(seed: 7, options: nil) }
    /// ```
    ///
    /// - Parameter body: Work to run on each sub-environment.
    /// - Returns: The result for each sub-environment, in slot order.
    /// - Throws: If the vector is closed or `body` throws.
    func call<Result>(_ body: (inout any Env) throws -> Result) throws -> [Result]

    /// Close all parallel environments and release resources.
    func close()
}

extension VectorEnv {
    public var unwrapped: any VectorEnv { self }

    /// Vector environments that do not expose their sub-environments cannot render them.
    public func render() throws -> [RenderOutput?] {
        throw GymnazoError.invalidConfiguration(
            "\(type(of: self)) does not expose its sub-environments for render()."
        )
    }

    /// Vector environments that do not expose their sub-environments cannot run `call`.
    public func call<Result>(_ body: (inout any Env) throws -> Result) throws -> [Result] {
        throw GymnazoError.invalidConfiguration(
            "\(type(of: self)) does not expose its sub-environments for call(_:)."
        )
    }

    public func reset(seed: UInt64? = nil) throws -> VectorResetResult {
        try reset(seed: seed, options: nil)
    }

    public func reset() throws -> VectorResetResult {
        try reset(seed: nil, options: nil)
    }
}
