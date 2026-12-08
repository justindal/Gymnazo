import MLX

/// A type-erased space that forwards to another space.
public struct AnySpace: Space {
    /// The wrapped space.
    public let base: any Space

    public var shape: [Int]? { base.shape }
    public var dtype: DType? { base.dtype }

    /// Wraps `space`.
    public init(_ space: any Space) {
        self.base = space
    }

    public func sample(
        key: MLXArray,
        mask: MLXArray?,
        probability: MLXArray?
    ) -> MLXArray {
        base.sample(key: key, mask: mask, probability: probability)
    }

    public func contains(_ x: MLXArray) -> Bool {
        base.contains(x)
    }
}
