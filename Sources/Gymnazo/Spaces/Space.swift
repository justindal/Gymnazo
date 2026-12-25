import Foundation
import MLX

/// A set of valid actions or observations, like Gymnasium's `Space`.
///
/// Spaces sample and check `MLXArray` values. Composite spaces such as ``Dict``, ``Tuple``,
/// ``Graph`` and ``OneOf`` also offer structured samples. See <doc:Spaces>.
public protocol Space {
    /// The shape of a sample, or `nil` when samples have no fixed shape.
    var shape: [Int]? { get }
    /// The data type of a sample, or `nil` when it varies.
    var dtype: DType? { get }

    /// Draws a random sample.
    ///
    /// - Parameters:
    ///   - key: The MLX random key.
    ///   - mask: Restricts sampling to allowed values, for spaces that support masks.
    ///   - probability: Sampling weights per value, for spaces that support them.
    /// - Returns: A sample that ``contains(_:)`` accepts.
    func sample(key: MLXArray, mask: MLXArray?, probability: MLXArray?) -> MLXArray

    /// Returns whether `x` is a member of the space.
    func contains(_ x: MLXArray) -> Bool
}

extension Space {
    public var shape: [Int]? { nil }
    public var dtype: DType? { nil }

    public func sample(
        key: MLXArray,
        mask: MLXArray? = nil,
        probability: MLXArray? = nil
    ) -> MLXArray {
        fatalError("Not implemented")
    }

    /// Draws a random sample without a mask or weights.
    public func sample(key: MLXArray) -> MLXArray {
        sample(key: key, mask: nil, probability: nil)
    }

    /// Draws a random sample from the values `mask` allows.
    public func sample(key: MLXArray, mask: MLXArray) -> MLXArray {
        sample(key: key, mask: mask, probability: nil)
    }

    /// Draws a random sample weighted by `probability`.
    public func sample(key: MLXArray, probability: MLXArray) -> MLXArray {
        sample(key: key, mask: nil, probability: probability)
    }

    /// Draws a random sample and advances `generator`, so the next call draws a new one.
    ///
    /// ```swift
    /// var generator = SeededGenerator(seed: 42)
    /// let action = env.actionSpace.sample(using: &generator)
    /// ```
    ///
    /// - Parameters:
    ///   - generator: The source of randomness. A ``SeededGenerator`` repeats the same samples for
    ///     the same seed.
    ///   - mask: Restricts sampling to allowed values, for spaces that support masks.
    ///   - probability: Sampling weights per value, for spaces that support them.
    /// - Returns: A sample that ``contains(_:)`` accepts.
    public func sample(
        using generator: inout some RandomNumberGenerator,
        mask: MLXArray? = nil,
        probability: MLXArray? = nil
    ) -> MLXArray {
        sample(key: MLX.key(generator.next()), mask: mask, probability: probability)
    }
}

/// Returns `space` as a ``Box``, looking through ``AnySpace``, or `nil` if it is not a box.
@inlinable
public func boxSpace(from space: any Space) -> Box? {
    if let box = space as? Box { return box }
    if let erased = space as? AnySpace, let box = erased.base as? Box { return box }
    return nil
}
