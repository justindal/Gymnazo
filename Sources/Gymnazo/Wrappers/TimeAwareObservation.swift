//
//  TimeAwareObservation.swift
//

import MLX

/// Adds the number of steps taken in the current episode to each observation.
///
/// Mirrors Gymnasium's `TimeAwareObservation`:
///
/// - For a ``Dict`` observation space, the time is added under `dictTimeKey` (default `"time"`).
/// - For a ``Tuple`` observation space, the time is appended as the last element.
/// - For any other space, the observation is flattened (as ``FlattenObservation`` does) and the
///   time is appended, which matches Gymnasium's default `flatten=True` output.
///
/// With `normalizeTime`, the time is `elapsedSteps / maxEpisodeSteps` in `[0, 1]`; otherwise it
/// is the raw step count. The episode length comes from `maxEpisodeSteps` if given, else from
/// `env.spec?.maxEpisodeSteps` (set by `Gymnazo.make`), else from a ``TimeLimit`` in the wrapper chain.
///
/// ```swift
/// var env = try await Gymnazo.make("CartPole").timeAware(normalizeTime: true)
/// ```
public struct TimeAwareObservation: Wrapper {
    public var env: any Env
    public let observationSpace: any Space

    /// Episode length used for the time space bound and for normalization.
    public let maxEpisodeSteps: Int

    /// Whether the time is normalized to `[0, 1]`.
    public let normalizeTime: Bool

    /// Number of steps taken since the last reset.
    public private(set) var elapsedSteps = 0

    private enum Layout {
        /// Flatten the observation, then append time.
        case flat(baseSpace: any Space)
        /// Insert time at `offset` in the flat dictionary observation.
        case insert(offset: Int)
        /// Append time to the flat tuple observation.
        case append
    }

    private let layout: Layout

    /// Creates a time-aware observation wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - normalizeTime: Whether to report time as a fraction of `maxEpisodeSteps`.
    ///   - maxEpisodeSteps: Episode length. Inferred from the spec or a ``TimeLimit`` when `nil`.
    ///   - dictTimeKey: Key for the time entry when the observation space is a ``Dict``.
    /// - Throws: ``GymnazoError/missingMaxEpisodeSteps`` if no episode length can be found,
    ///   ``GymnazoError/invalidMaxEpisodeSteps(_:)`` if it is not positive,
    ///   ``GymnazoError/invalidConfiguration(_:)`` if `dictTimeKey` already exists, or
    ///   ``GymnazoError/invalidObservationSpace`` if the observation space can't be extended.
    public init(
        env: any Env,
        normalizeTime: Bool = false,
        maxEpisodeSteps: Int? = nil,
        dictTimeKey: String = "time"
    ) throws {
        guard let steps = maxEpisodeSteps ?? Self.inferMaxEpisodeSteps(env) else {
            throw GymnazoError.missingMaxEpisodeSteps
        }
        guard steps > 0 else {
            throw GymnazoError.invalidMaxEpisodeSteps(steps)
        }

        let timeSpace = Box(
            low: 0,
            high: normalizeTime ? 1 : Float(steps),
            shape: [1],
            dtype: normalizeTime ? .float32 : .int32
        )

        switch env.observationSpace {
        case let dict as Dict:
            guard dict.spaces[dictTimeKey] == nil else {
                throw GymnazoError.invalidConfiguration(
                    "The dictTimeKey \"\(dictTimeKey)\" already exists in the observation space."
                )
            }
            let before = CompositeObservationLayout.sortedKeys(dict).filter { $0 < dictTimeKey }
            let offset = try CompositeObservationLayout(before.map { dict.spaces[$0]! }).count
            var spaces = dict.spaces
            spaces[dictTimeKey] = timeSpace
            self.observationSpace = Dict(spaces)
            self.layout = .insert(offset: offset)
        case let tuple as Tuple:
            _ = try CompositeObservationLayout(tuple.spaces)
            self.observationSpace = Tuple(tuple.spaces + [timeSpace])
            self.layout = .append
        default:
            let flat = try FlattenObservation.transformedSpace(env.observationSpace)
            let dtype = flat.dtype ?? .float32
            let timeHigh = MLXArray([normalizeTime ? Float(1) : Float(steps)]).asType(dtype)
            self.observationSpace = Box(
                low: MLX.concatenated([flat.low.reshaped([-1]), MLXArray.zeros([1], dtype: dtype)]),
                high: MLX.concatenated([flat.high.reshaped([-1]), timeHigh]),
                dtype: dtype
            )
            self.layout = .flat(baseSpace: env.observationSpace)
        }

        self.env = env
        self.maxEpisodeSteps = steps
        self.normalizeTime = normalizeTime
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        elapsedSteps = 0
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: try augment(result.obs), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        elapsedSteps += 1
        var result = try env.step(action)
        result.obs = try augment(result.obs)
        return result
    }

    private func augment(_ observation: MLXArray) throws -> MLXArray {
        let time: MLXArray =
            normalizeTime
            ? MLXArray([Float(elapsedSteps) / Float(maxEpisodeSteps)])
            : MLXArray([Int32(elapsedSteps)])

        switch layout {
        case .flat(let baseSpace):
            let flat = try FlattenObservation.transform(observation, from: baseSpace)
            return MLX.concatenated([flat, time.asType(flat.dtype)])
        case .insert(let offset):
            let flat = observation.reshaped([-1])
            let count = flat.size
            var parts: [MLXArray] = []
            if offset > 0 { parts.append(flat[0..<offset]) }
            parts.append(time.asType(flat.dtype))
            if offset < count { parts.append(flat[offset..<count]) }
            return MLX.concatenated(parts)
        case .append:
            let flat = observation.reshaped([-1])
            return MLX.concatenated([flat, time.asType(flat.dtype)])
        }
    }

    /// Finds the episode length from the spec or the first ``TimeLimit`` in the wrapper chain.
    static func inferMaxEpisodeSteps(_ env: any Env) -> Int? {
        if let steps = env.spec?.maxEpisodeSteps, steps > 0 {
            return steps
        }
        var current: any Env = env
        while true {
            if let timeLimit = current as? TimeLimit {
                return timeLimit.maxEpisodeSteps
            }
            guard let wrapper = current as? any Wrapper else { return nil }
            current = wrapper.env
        }
    }
}
