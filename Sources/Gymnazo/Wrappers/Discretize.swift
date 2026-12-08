//
//  Discretize.swift
//

import MLX

/// Shared bin bookkeeping for ``DiscretizeObservation`` and ``DiscretizeAction``.
struct UniformBins {
    let low: [Float]
    let high: [Float]
    let bins: [Int]

    var dimensions: Int { bins.count }
    var flatCount: Int { bins.reduce(1, *) }

    init(box: Box, bins: [Int], role: String) throws {
        let low = box.low.asType(.float32).reshaped([-1]).asArray(Float.self)
        let high = box.high.asType(.float32).reshaped([-1]).asArray(Float.self)
        guard low.allSatisfy(\.isFinite), high.allSatisfy(\.isFinite) else {
            throw GymnazoError.invalidConfiguration(
                "Discretization requires a finite \(role) space, got low=\(low), high=\(high)."
            )
        }
        let resolved = bins.count == 1 ? [Int](repeating: bins[0], count: low.count) : bins
        guard resolved.count == low.count else {
            throw GymnazoError.invalidConfiguration(
                "bins must match \(role) dimensions: expected \(low.count), got \(bins.count)."
            )
        }
        guard resolved.allSatisfy({ $0 >= 1 }) else {
            throw GymnazoError.invalidConfiguration("bins must be at least 1, got \(resolved).")
        }
        self.low = low
        self.high = high
        self.bins = resolved
    }

    /// The `index`-th of the `bins[dim] + 1` evenly spaced edges along `dim`.
    ///
    /// Interpolates in `Double` as `(low * (n - i) + high * i) / n` so the end edges are exact and
    /// the middle edge of a symmetric range is exactly zero.
    func edge(_ dim: Int, _ index: Int) -> Float {
        let n = Double(bins[dim])
        let i = Double(index)
        return Float((Double(low[dim]) * (n - i) + Double(high[dim]) * i) / n)
    }

    /// Center of bin `index` along `dim`.
    func center(_ dim: Int, _ index: Int) -> Float {
        0.5 * (edge(dim, index) + edge(dim, index + 1))
    }

    /// Bin index of `value` along `dim`, with out-of-range values clipped to the end bins.
    func binIndex(_ dim: Int, _ value: Float) -> Int {
        var index = 0
        for interior in 1..<bins[dim] where value >= edge(dim, interior) {
            index = interior
        }
        return index
    }

    /// Row-major flat index of per-dimension bin indices.
    func flatten(_ indices: [Int]) -> Int {
        zip(indices, bins).reduce(0) { $0 * $1.1 + $1.0 }
    }

    /// Per-dimension bin indices of a row-major flat index.
    func unflatten(_ flat: Int) -> [Int] {
        var remaining = flat
        var indices = [Int](repeating: 0, count: bins.count)
        for dim in bins.indices.reversed() {
            indices[dim] = remaining % bins[dim]
            remaining /= bins[dim]
        }
        return indices
    }
}

/// Uniformly discretizes a bounded ``Box`` observation space.
///
/// Mirrors Gymnasium's `DiscretizeObservation` (added in 1.2.1). Each dimension is split into
/// `bins` equal-width intervals. By default the bin indices are combined (row-major) into a
/// single ``Discrete`` observation; with `multidiscrete: true` they are returned as a
/// ``MultiDiscrete`` observation instead.
///
/// ```swift
/// var env = try MountainCar().observationsDiscretized(bins: 10)  // Discrete(n: 100)
/// ```
public struct DiscretizeObservation: Wrapper {
    public var env: any Env
    public let observationSpace: any Space

    /// Number of bins per observation dimension.
    public var bins: [Int] { grid.bins }

    /// Whether observations are returned as ``MultiDiscrete`` indices.
    public let multidiscrete: Bool

    private let grid: UniformBins

    /// Creates the wrapper with the same bin count for every dimension.
    public init(env: any Env, bins: Int, multidiscrete: Bool = false) throws {
        try self.init(env: env, bins: [bins], multidiscrete: multidiscrete)
    }

    /// Creates the wrapper with a bin count per dimension.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its observation space must be a finite ``Box``.
    ///   - bins: Bins per dimension, or a single count applied to every dimension.
    ///   - multidiscrete: Return ``MultiDiscrete`` indices instead of one ``Discrete`` index.
    /// - Throws: ``GymnazoError/invalidObservationSpace`` if the space is not a ``Box``, or
    ///   ``GymnazoError/invalidConfiguration(_:)`` for unbounded spaces or invalid bins.
    public init(env: any Env, bins: [Int], multidiscrete: Bool = false) throws {
        guard let box = boxSpace(from: env.observationSpace) else {
            throw GymnazoError.invalidObservationSpace
        }
        let grid = try UniformBins(box: box, bins: bins, role: "observation")
        self.env = env
        self.grid = grid
        self.multidiscrete = multidiscrete
        self.observationSpace =
            multidiscrete ? MultiDiscrete(grid.bins) : Discrete(n: grid.flatCount)
    }

    /// Discretizes one observation.
    public func observation(_ observation: MLXArray) -> MLXArray {
        let values = observation.asType(.float32).reshaped([-1]).asArray(Float.self)
        let indices = (0..<grid.dimensions).map { grid.binIndex($0, values[$0]) }
        if multidiscrete {
            return MLXArray(indices.map { Int32($0) })
        }
        return MLXArray([Int32(grid.flatten(indices))])
    }

    /// Returns the lower and upper edges of the bin a discretized observation falls in.
    public func revertObservation(_ observation: MLXArray) -> (low: MLXArray, high: MLXArray) {
        let raw = observation.asType(.int32).reshaped([-1]).asArray(Int32.self).map(Int.init)
        let indices = multidiscrete ? raw : grid.unflatten(raw.first ?? 0)
        let lows = indices.enumerated().map { grid.edge($0.offset, $0.element) }
        let highs = indices.enumerated().map { grid.edge($0.offset, $0.element + 1) }
        return (MLXArray(lows), MLXArray(highs))
    }

    public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        let result = try env.reset(seed: seed, options: options)
        return Reset(obs: observation(result.obs), info: result.info)
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        var result = try env.step(action)
        result.obs = observation(result.obs)
        return result
    }
}

/// Uniformly discretizes a bounded ``Box`` action space.
///
/// Mirrors Gymnasium's `DiscretizeAction` (added in 1.2.1). Each dimension is split into `bins`
/// equal-width intervals and an action selects the center of one interval per dimension. By
/// default the wrapper accepts a single ``Discrete`` index (row-major over all dimensions);
/// with `multidiscrete: true` it accepts ``MultiDiscrete`` indices instead.
///
/// ```swift
/// var env = try Pendulum().actionsDiscretized(bins: 10)  // Discrete(n: 10)
/// ```
public struct DiscretizeAction: Wrapper {
    public var env: any Env
    public let actionSpace: any Space

    /// Number of bins per action dimension.
    public var bins: [Int] { grid.bins }

    /// Whether actions are given as ``MultiDiscrete`` indices.
    public let multidiscrete: Bool

    private let grid: UniformBins
    private let innerShape: [Int]
    private let innerDtype: DType

    /// Creates the wrapper with the same bin count for every dimension.
    public init(env: any Env, bins: Int, multidiscrete: Bool = false) throws {
        try self.init(env: env, bins: [bins], multidiscrete: multidiscrete)
    }

    /// Creates the wrapper with a bin count per dimension.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap. Its action space must be a finite ``Box``.
    ///   - bins: Bins per dimension, or a single count applied to every dimension.
    ///   - multidiscrete: Accept ``MultiDiscrete`` indices instead of one ``Discrete`` index.
    /// - Throws: ``GymnazoError/invalidActionType(expected:actual:)`` if the space is not a ``Box``,
    ///   or ``GymnazoError/invalidConfiguration(_:)`` for unbounded spaces or invalid bins.
    public init(env: any Env, bins: [Int], multidiscrete: Bool = false) throws {
        guard let box = boxSpace(from: env.actionSpace) else {
            throw GymnazoError.invalidActionType(
                expected: "Box",
                actual: String(describing: type(of: env.actionSpace))
            )
        }
        let grid = try UniformBins(box: box, bins: bins, role: "action")
        self.env = env
        self.grid = grid
        self.multidiscrete = multidiscrete
        self.innerShape = box.shape ?? [grid.dimensions]
        self.innerDtype = box.dtype ?? .float32
        self.actionSpace =
            multidiscrete ? MultiDiscrete(grid.bins) : Discrete(n: grid.flatCount)
    }

    /// Maps a discrete action to the matching bin centers of the inner ``Box`` space.
    public func action(_ action: MLXArray) throws -> MLXArray {
        let raw = action.asType(.int32).reshaped([-1]).asArray(Int32.self).map(Int.init)
        let indices: [Int]
        if multidiscrete {
            guard raw.count == grid.dimensions else {
                throw GymnazoError.invalidAction(
                    "Expected \(grid.dimensions) indices, got \(raw.count)."
                )
            }
            indices = raw
        } else {
            guard raw.count == 1 else {
                throw GymnazoError.invalidAction("Expected one discrete index, got \(raw.count).")
            }
            indices = grid.unflatten(raw[0])
        }
        let centers = indices.enumerated().map { dim, index in
            grid.center(dim, min(max(index, 0), grid.bins[dim] - 1))
        }
        return MLXArray(centers).reshaped(innerShape).asType(innerDtype)
    }

    /// Maps a continuous action to the discrete action whose bin center is closest.
    public func revertAction(_ action: MLXArray) -> MLXArray {
        let values = action.asType(.float32).reshaped([-1]).asArray(Float.self)
        let indices = (0..<grid.dimensions).map { grid.binIndex($0, values[$0]) }
        if multidiscrete {
            return MLXArray(indices.map { Int32($0) })
        }
        return MLXArray([Int32(grid.flatten(indices))])
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        try env.step(self.action(action))
    }
}
