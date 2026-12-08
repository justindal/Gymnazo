import MLX

/// A sample from a ``OneOf`` space: the chosen sub-space index and its value.
public struct OneOfSample {
    /// The index of the chosen sub-space.
    public let index: Int
    /// The sample from the chosen sub-space.
    public let value: Any

    /// Creates a one-of sample.
    ///
    /// - Parameters:
    ///   - index: The index of the chosen sub-space.
    ///   - value: The sample from that sub-space.
    public init(index: Int, value: Any) {
        self.index = index
        self.value = value
    }
}

/// A space whose samples come from exactly one of several sub-spaces.
///
/// Matches Gymnasium's `OneOf`. ``sampleOneOf(key:mask:probability:)`` returns the
/// chosen index and its sample. ``sample(key:mask:probability:)`` returns a packed
/// float32 vector `[index, subSample..., zeroPadding...]` of length ``packedSize``.
public struct OneOf: Space {
    /// The sub-spaces, in order.
    public let spaces: [any Space]

    /// Creates a one-of space from ordered sub-spaces.
    ///
    /// - Parameter spaces: The sub-spaces. Each must have a fixed packed size.
    public init(_ spaces: [any Space]) {
        precondition(!spaces.isEmpty, "OneOf requires at least one sub-space")
        precondition(
            spaces.allSatisfy { packedElementCount(of: $0) != nil },
            "OneOf sub-spaces must have a fixed size"
        )
        self.spaces = spaces
    }

    /// Creates a one-of space from ordered sub-spaces.
    ///
    /// - Parameter spaces: The sub-spaces. Each must have a fixed packed size.
    public init(_ spaces: any Space...) {
        self.init(spaces)
    }

    public var shape: [Int]? { nil }
    public var dtype: DType? { nil }

    /// The length of a packed sample: one index slot plus the largest sub-space.
    public var packedSize: Int {
        1 + (spaces.compactMap { packedElementCount(of: $0) }.max() ?? 0)
    }

    /// The sub-space at `index`.
    public subscript(index: Int) -> any Space {
        spaces[index]
    }

    /// Samples a sub-space index and a value from that sub-space.
    ///
    /// - Parameters:
    ///   - key: The random key.
    ///   - mask: Optional `[spaces.count]` mask of sub-spaces that may be chosen.
    ///   - probability: Optional `[spaces.count]` probabilities of choosing each sub-space.
    /// - Returns: The chosen index and its sample.
    public func sampleOneOf(
        key: MLXArray,
        mask: MLXArray? = nil,
        probability: MLXArray? = nil
    ) -> (index: Int, value: MLXArray) {
        let keys = MLX.split(key: key, into: 2)
        let chooser = Discrete(n: spaces.count)
        let index = Int(
            chooser.sample(key: keys[0], mask: mask, probability: probability)
                .singletonValue(Int32.self)
        )
        return (index, spaces[index].sample(key: keys[1], mask: nil, probability: nil))
    }

    /// Samples and returns the packed representation.
    public func sample(key: MLXArray, mask: MLXArray?, probability: MLXArray?) -> MLXArray {
        let (index, value) = sampleOneOf(key: key, mask: mask, probability: probability)
        return pack(index: index, value: value)
    }

    /// Packs a sub-space sample as `[index, value..., zeroPadding...]`.
    ///
    /// - Parameters:
    ///   - index: The chosen sub-space index.
    ///   - value: The sub-space sample.
    /// - Returns: A float32 vector of length ``packedSize``.
    public func pack(index: Int, value: MLXArray) -> MLXArray {
        precondition(spaces.indices.contains(index), "OneOf index out of range")
        let flat = value.reshaped([-1]).asType(.float32)
        let padding = packedSize - 1 - flat.size
        precondition(padding >= 0, "OneOf value is larger than its sub-space")
        return MLX.concatenated([
            MLXArray([Float(index)]),
            flat,
            MLX.zeros([padding], dtype: .float32),
        ])
    }

    /// Returns `true` when `x` is a packed sample whose index and value are valid and whose padding is zero.
    public func contains(_ x: MLXArray) -> Bool {
        let flat = x.reshaped([-1])
        guard flat.size == packedSize else { return false }
        let indexValue = flat[0].asType(.float32).item(Float.self)
        guard indexValue.rounded() == indexValue, indexValue >= 0,
            indexValue < Float(spaces.count)
        else { return false }
        let index = Int(indexValue)
        guard let size = packedElementCount(of: spaces[index]) else { return false }
        guard packedSliceContains(flat[1..<(1 + size)], space: spaces[index]) else {
            return false
        }
        guard 1 + size < packedSize else { return true }
        return (flat[(1 + size)...] .== 0).all().item(Bool.self)
    }

    /// Returns `true` when `index` names a sub-space and `value` belongs to it.
    ///
    /// - Parameters:
    ///   - index: The sub-space index.
    ///   - value: The sub-space sample.
    public func containsOneOf(index: Int, value: MLXArray) -> Bool {
        spaces.indices.contains(index) && spaces[index].contains(value)
    }
}
