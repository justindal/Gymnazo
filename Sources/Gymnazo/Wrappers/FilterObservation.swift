//
//  FilterObservation.swift
//

import MLX

/// Keeps a subset of the entries of a ``Dict`` or ``Tuple`` observation.
///
/// Mirrors Gymnasium's `FilterObservation`. On the `Env` path, ``Dict`` and ``Tuple``
/// observations are flat arrays (dictionary entries in sorted key order), so the wrapper
/// slices out the selected entries and returns them in the same flat layout.
///
/// ```swift
/// var env = try env.filteringObservation(keys: ["position", "velocity"])
/// var env = try env.filteringObservation(indices: [0, 2])
/// ```
///
/// Every sub-space that the observation contains must have a fixed shape.
public struct FilterObservation: Wrapper {
    public var env: any Env
    public let observationSpace: any Space

    /// Dictionary keys kept, when filtering a ``Dict`` observation.
    public let filterKeys: [String]?

    /// Tuple indices kept, in output order, when filtering a ``Tuple`` observation.
    public let filterIndices: [Int]?

    private let layout: CompositeObservationLayout
    private let segments: [Int]

    /// Creates a filter that keeps the given keys of a ``Dict`` observation.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must be a ``Dict``.
    ///   - keys: Keys to keep. They must exist and must not repeat.
    /// - Throws: ``GymnazoError/invalidObservationSpace`` if the space is not a ``Dict`` with
    ///   shaped sub-spaces, or ``GymnazoError/invalidConfiguration(_:)`` for invalid keys.
    public init(env: any Env, keys: [String]) throws {
        guard let dict = env.observationSpace as? Dict else {
            throw GymnazoError.invalidObservationSpace
        }
        guard !keys.isEmpty else {
            throw GymnazoError.invalidConfiguration(
                "The observation space is empty after filtering all keys."
            )
        }
        guard Set(keys).count == keys.count else {
            throw GymnazoError.invalidConfiguration("Duplicate filter keys: \(keys).")
        }
        let missing = keys.filter { dict.spaces[$0] == nil }
        guard missing.isEmpty else {
            throw GymnazoError.invalidConfiguration(
                "Filter keys \(missing) are not in the observation space."
            )
        }
        let sortedKeys = CompositeObservationLayout.sortedKeys(dict)
        let kept = Set(keys)
        self.env = env
        self.layout = try CompositeObservationLayout(dict: dict)
        self.segments = sortedKeys.indices.filter { kept.contains(sortedKeys[$0]) }
        self.filterKeys = keys
        self.filterIndices = nil
        self.observationSpace = Dict(dict.spaces.filter { kept.contains($0.key) })
    }

    /// Creates a filter that keeps the given indices of a ``Tuple`` observation.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must be a ``Tuple``.
    ///   - indices: Indices to keep, in output order. They must be in range and must not repeat.
    /// - Throws: ``GymnazoError/invalidObservationSpace`` if the space is not a ``Tuple`` with
    ///   shaped sub-spaces, or ``GymnazoError/invalidConfiguration(_:)`` for invalid indices.
    public init(env: any Env, indices: [Int]) throws {
        guard let tuple = env.observationSpace as? Tuple else {
            throw GymnazoError.invalidObservationSpace
        }
        guard !indices.isEmpty else {
            throw GymnazoError.invalidConfiguration(
                "The observation space is empty after filtering all indices."
            )
        }
        guard Set(indices).count == indices.count else {
            throw GymnazoError.invalidConfiguration("Duplicate filter indices: \(indices).")
        }
        let outOfRange = indices.filter { !tuple.spaces.indices.contains($0) }
        guard outOfRange.isEmpty else {
            throw GymnazoError.invalidConfiguration(
                "Filter indices \(outOfRange) are outside a tuple of length \(tuple.spaces.count)."
            )
        }
        self.env = env
        self.layout = try CompositeObservationLayout(tuple.spaces)
        self.segments = indices
        self.filterKeys = nil
        self.filterIndices = indices
        self.observationSpace = Tuple(indices.map { tuple.spaces[$0] })
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: layout.gather(result.obs, segments: segments), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        var result = try env.step(action)
        result.obs = layout.gather(result.obs, segments: segments)
        return result
    }
}
