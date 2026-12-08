import MLX

/// A vector environment that wraps another ``VectorEnv`` and forwards everything to it by default.
///
/// Conforming types override only the members they change. This mirrors Gymnasium's
/// `gymnasium.vector.VectorWrapper` and the single-environment ``Wrapper`` protocol.
@MainActor
public protocol VectorWrapper: VectorEnv, AnyObject {
    /// The wrapped vector environment.
    var env: any VectorEnv { get }
}

extension VectorWrapper {
    public var numEnvs: Int { env.numEnvs }

    public var singleObservationSpace: any Space { env.singleObservationSpace }

    public var singleActionSpace: any Space { env.singleActionSpace }

    public var observationSpace: any Space { env.observationSpace }

    public var actionSpace: any Space { env.actionSpace }

    public var spec: EnvSpec? {
        get { env.spec }
        set { env.spec = newValue }
    }

    public var renderMode: RenderMode? { env.renderMode }

    public var autoresetMode: AutoresetMode { env.autoresetMode }

    public var closed: Bool { env.closed }

    public var unwrapped: any VectorEnv { env.unwrapped }

    public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
        try env.step(actions)
    }

    public func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult {
        try env.reset(seed: seed, options: options)
    }

    public func render() throws -> [RenderOutput?] {
        try env.render()
    }

    public func call<Result>(_ body: (inout any Env) throws -> Result) throws -> [Result] {
        try env.call(body)
    }

    public func close() {
        env.close()
    }
}

/// Returns the batched space for `numEnvs` copies of `single`.
///
/// ``Box`` spaces gain a leading `numEnvs` dimension; other spaces are returned unchanged,
/// matching ``SyncVectorEnv``.
func vectorBatchedSpace(_ single: any Space, numEnvs: Int) -> any Space {
    if let box = single as? Box {
        return batchedBox(space: box, numEnvs: numEnvs)
    }
    return single
}

// MARK: - Observation

/// Base class for vector wrappers that transform batched observations.
///
/// Override ``observations(_:)`` to transform the `[numEnvs, ...]` batch returned by `reset` and
/// `step`. Terminal observations stored under `info["final_observation"]` are passed through
/// ``finalObservation(_:)``, which by default runs ``observations(_:)`` on a batch of one.
/// Override it when the batched transform has side effects (for example, updating statistics).
///
/// Override ``singleObservationSpace`` (and ``observationSpace`` when the batched space is not a
/// ``Box``) when the transform changes the space.
@MainActor
open class VectorObservationWrapper: VectorWrapper {
    public let env: any VectorEnv

    /// Wraps `env`.
    public init(env: any VectorEnv) {
        self.env = env
    }

    open var singleObservationSpace: any Space { env.singleObservationSpace }

    open var observationSpace: any Space { env.observationSpace }

    /// Transforms a batch of observations with shape `[numEnvs, ...]`.
    open func observations(_ observations: MLXArray) throws -> MLXArray {
        observations
    }

    /// Transforms one sub-environment's terminal observation (no leading batch axis).
    open func finalObservation(_ observation: MLXArray) throws -> MLXArray {
        try observations(observation.expandedDimensions(axis: 0)).squeezed(axis: 0)
    }

    public func reset(seed: UInt64?, options: EnvOptions?) throws -> VectorResetResult {
        let result = try env.reset(seed: seed, options: options)
        return VectorResetResult(
            observations: try observations(result.observations),
            infos: try transformFinalObservations(result.infos)
        )
    }

    public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
        let result = try env.step(actions)
        return VectorStepResult(
            observations: try observations(result.observations),
            rewards: result.rewards,
            terminations: result.terminations,
            truncations: result.truncations,
            infos: try transformFinalObservations(result.infos)
        )
    }

    private func transformFinalObservations(_ infos: [Info]) throws -> [Info] {
        var infos = infos
        for index in infos.indices {
            guard let final = infos[index][EnvInfoKey.finalObservation]?.tensor else { continue }
            infos[index][EnvInfoKey.finalObservation] = .tensor(try finalObservation(final))
        }
        return infos
    }
}

// MARK: - Action

/// Base class for vector wrappers that transform actions before they reach the inner environment.
///
/// Override ``actions(_:)``, and override ``singleActionSpace``/``actionSpace`` when the wrapper
/// accepts a different action space than the inner environment.
@MainActor
open class VectorActionWrapper: VectorWrapper {
    public let env: any VectorEnv

    /// Wraps `env`.
    public init(env: any VectorEnv) {
        self.env = env
    }

    open var singleActionSpace: any Space { env.singleActionSpace }

    open var actionSpace: any Space { env.actionSpace }

    /// Transforms the per-slot actions before they are passed to the inner environment.
    open func actions(_ actions: [MLXArray]) throws -> [MLXArray] {
        actions
    }

    public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
        try env.step(self.actions(actions))
    }
}

// MARK: - Reward

/// Base class for vector wrappers that transform the `[numEnvs]` reward batch.
@MainActor
open class VectorRewardWrapper: VectorWrapper {
    public let env: any VectorEnv

    /// Wraps `env`.
    public init(env: any VectorEnv) {
        self.env = env
    }

    /// Transforms the `[numEnvs]` reward batch.
    open func rewards(_ rewards: MLXArray) throws -> MLXArray {
        rewards
    }

    public func step(_ actions: [MLXArray]) throws -> VectorStepResult {
        let result = try env.step(actions)
        return VectorStepResult(
            observations: result.observations,
            rewards: try rewards(result.rewards),
            terminations: result.terminations,
            truncations: result.truncations,
            infos: result.infos
        )
    }
}

/// Namespace for Gymnasium-style vector wrappers that operate on a ``VectorEnv``.
///
/// The names match Gymnasium's `gymnasium.wrappers.vector` module. They live under this namespace
/// so they don't clash with the single-environment wrappers of the same name.
///
/// Gymnasium's `FilterObservation` and `DictInfoToList` have no counterpart here: ``VectorEnv``
/// observations are always a single batched `MLXArray` (never a `Dict`), and infos are already a
/// per-slot `[Info]` list.
public enum VectorWrappers {}
