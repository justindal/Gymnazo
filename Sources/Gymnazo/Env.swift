import MLX

/// A reinforcement learning environment, the Swift counterpart of Gymnasium's `Env`.
///
/// An environment exposes an ``actionSpace`` and an ``observationSpace``, starts an episode
/// with ``reset(seed:options:)`` and advances it with ``step(_:)``. Observations and actions
/// are `MLXArray` values.
///
/// ```swift
/// var env = try await Gymnazo.make("CartPole")
/// var reset = try env.reset(seed: 42)
/// let step = try env.step(MLXArray(Int32(1)))
/// ```
public nonisolated protocol Env {
    /// The space that valid actions belong to.
    var actionSpace: any Space { get }
    /// The space that observations belong to.
    var observationSpace: any Space { get }
    /// The registry entry the environment was made from, or `nil` when it was created directly.
    var spec: EnvSpec? { get set }
    /// How ``render()`` presents the environment, or `nil` to disable rendering.
    var renderMode: RenderMode? { get set }

    /// The innermost environment, with every wrapper removed.
    var unwrapped: any Env { get }

    /// Runs one timestep of the environment with the given action.
    ///
    /// - Parameter action: An action from ``actionSpace``.
    /// - Returns: The next observation, the reward, the termination and truncation flags, and info.
    /// - Throws: ``GymnazoError`` when the action is invalid or the environment needs a reset.
    mutating func step(_ action: MLXArray) throws -> Step

    /// Starts a new episode and returns its first observation.
    ///
    /// - Parameters:
    ///   - seed: Seeds the environment's random number generator, or `nil` to keep its state.
    ///   - options: Environment-specific reset options.
    /// - Returns: The initial observation and info.
    mutating func reset(
        seed: UInt64?,
        options: EnvOptions?
    ) throws -> Reset

    /// Renders the current state using ``renderMode``.
    ///
    /// - Returns: The rendered frame, or `nil` when the render mode produces no output.
    @discardableResult
    func render() throws -> RenderOutput?

    /// Releases resources held by the environment.
    mutating func close()
}

/// The result of ``Env/step(_:)``.
public struct Step {
    /// The observation after the action.
    public var obs: MLXArray
    /// The reward for the action.
    public var reward: Double
    /// Whether the episode reached a terminal state.
    public var terminated: Bool
    /// Whether the episode ended for another reason, such as a time limit.
    public var truncated: Bool
    /// Auxiliary diagnostic information.
    public var info: Info

    /// Creates a step result.
    public init(
        obs: MLXArray,
        reward: Double,
        terminated: Bool,
        truncated: Bool,
        info: Info = Info()
    ) {
        self.obs = obs
        self.reward = reward
        self.terminated = terminated
        self.truncated = truncated
        self.info = info
    }
}

/// The result of ``Env/reset(seed:options:)``.
public struct Reset {
    /// The first observation of the episode.
    public var obs: MLXArray
    /// Auxiliary diagnostic information.
    public var info: Info

    /// Creates a reset result.
    public init(obs: MLXArray, info: Info = Info()) {
        self.obs = obs
        self.info = info
    }
}

/// Keys that environments and wrappers write into ``Info``.
public enum EnvInfoKey {
    /// Which actions are allowed next: one Boolean, or 0 or 1, for each action.
    ///
    /// Report it from both reset and step. ``DQN``, ``PPO`` and ``TabularAgent`` then only choose
    /// allowed actions. An environment still has to handle the others, because other callers may
    /// take them.
    public static let actionMask = "action_mask"
    /// The last observation of an episode that was reset automatically.
    public static let finalObservation = "final_observation"
    /// The info of an episode that was reset automatically.
    public static let finalInfo = "final_info"
    /// Episode statistics written by ``RecordEpisodeStatistics``.
    public static let episode = "episode"
    /// Set when ``TimeLimit`` truncates an episode.
    public static let timeLimitTruncated = "TimeLimit.truncated"
}

extension Env {
    /// Starts a new episode with the given seed.
    public mutating func reset(seed: UInt64) throws -> Reset {
        try self.reset(seed: seed, options: nil)
    }

    /// Starts a new episode without reseeding.
    public mutating func reset() throws -> Reset {
        try self.reset(seed: nil, options: nil)
    }

    /// Starts a new episode with the given options, without reseeding.
    public mutating func reset(options: EnvOptions?) throws -> Reset {
        try self.reset(seed: nil, options: options)
    }

    public var unwrapped: any Env {
        self
    }

    @discardableResult
    public func render() throws -> RenderOutput? {
        nil
    }

    public mutating func close() {}
}
