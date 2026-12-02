/// An actor-owned vector of typed environments that wrappers can stack.
///
/// ``AnyValueVectorEnvironment``, ``TransformAnyValueVectorEnvironment``, and
/// every `…ValueVectorEnvironment` wrapper conform to this protocol, so each
/// wrapper accepts any other as its base.
public protocol ValueVectorEnvironment: Actor {
    /// The number of environment slots.
    nonisolated var numEnvs: Int { get }
    /// The space of each slot's observation.
    nonisolated var observationSpace: AnyValueSpace { get }
    /// The space of each slot's action.
    nonisolated var actionSpace: AnyValueSpace { get }
    /// When finished slots are reset.
    nonisolated var autoresetMode: AutoresetMode { get }

    /// Resets every slot.
    ///
    /// - Parameters:
    ///   - seed: Optional base seed; each slot receives a derived seed.
    ///   - options: Reset options passed to every slot.
    /// - Returns: Batched observations and reset metadata.
    /// - Throws: If a slot reset fails or the vector is in an invalid state.
    func reset(
        seed: UInt64?,
        options: ValueResetOptions?
    ) async throws -> ValueVectorReset<SpaceValue>

    /// Steps every slot with one action per environment.
    ///
    /// - Parameter actions: One action for each environment slot.
    /// - Returns: Batched observations, rewards, terminal flags, and metadata.
    /// - Throws: If the vector requires reset, action count is wrong, or a slot fails.
    func step(_ actions: [SpaceValue]) async throws -> ValueVectorStep<SpaceValue>

    /// Closes the vector and everything it wraps.
    func close() async throws
}

extension AnyValueVectorEnvironment: ValueVectorEnvironment {}
