import MLX

/// A type-erased view of a ``SequenceSpace``.
public protocol AnySequenceSpace {
    /// The shortest allowed length.
    var minLength: Int { get }
    /// The longest allowed length.
    var maxLength: Int { get }
    /// The space of each element.
    var elementSpace: any TensorSpace { get }
}

/// A padded, fixed-shape representation of a variable-length sequence.
///
/// This is the sample type for ``SequenceSpace``. The first dimension of `values` is `maxLength` and `mask`
/// indicates which leading items are valid.
public struct SequenceSample {
    /// The elements, padded to `maxLength` rows.
    public let values: MLXArray
    /// Which rows of ``values`` are real elements.
    public let mask: MLXArray

    /// Creates a sequence sample.
    ///
    /// - Parameters:
    ///   - values: A tensor of shape `[maxLength] + elementShape`.
    ///   - mask: A boolean vector of shape `[maxLength]` where `true` means "valid element".
    public init(values: MLXArray, mask: MLXArray) {
        self.values = values
        self.mask = mask
    }
}

/// A space representing variable-length sequences of elements from an inner space.
public struct SequenceSpace<Inner: TensorSpace>: Space, AnySequenceSpace {
    /// The space of each element.
    public let space: Inner
    /// The shortest allowed length.
    public let minLength: Int
    /// The longest allowed length, and the padded length of samples.
    public let maxLength: Int

    private let elementShape: [Int]
    private let elementCount: Int

    /// Creates a sequence space.
    ///
    /// - Parameters:
    ///   - space: The element space.
    ///   - minLength: Minimum sampled length (inclusive).
    ///   - maxLength: Maximum sampled length (inclusive) and the padded length of returned samples.
    /// - Precondition: `0 <= minLength <= maxLength`.
    public init(space: Inner, minLength: Int = 0, maxLength: Int) {
        precondition(minLength >= 0, "minLength must be non-negative")
        precondition(maxLength >= minLength, "maxLength must be >= minLength")
        guard let shape = space.shape else {
            fatalError("SequenceSpace requires an inner space with a defined shape")
        }
        self.space = space
        self.minLength = minLength
        self.maxLength = maxLength
        self.elementShape = shape
        self.elementCount = shape.reduce(1, *)
    }

    public var shape: [Int]? { nil }
    public var dtype: DType? { nil }
    /// ``space``, type-erased.
    public var elementSpace: any TensorSpace { space }

    /// Samples a sequence from the space and returns just the values tensor.
    public func sample(key: MLXArray, mask: MLXArray?, probability: MLXArray?) -> MLXArray {
        sampleSequence(key: key, mask: mask, probability: probability).values
    }

    /// Samples a sequence from the space.
    ///
    /// - Returns: A padded ``SequenceSample`` where `mask` is `true` for a prefix of length `L` and `false` elsewhere.
    /// - Note: `mask` and `probability` are currently ignored.
    public func sampleSequence(key: MLXArray, mask: MLXArray?, probability: MLXArray?)
        -> SequenceSample
    {
        precondition(mask == nil || probability == nil, "Provide either mask or probability")
        let keys = MLX.split(key: key, into: 2)
        let lenKey = keys[0]
        let valKey = keys[1]

        let length: Int
        if let source = mask ?? probability {
            let count = maxLength - minLength + 1
            precondition(
                source.shape == [count], "Sequence length controls must match the length range")
            let logits: MLXArray
            if mask != nil {
                let valid = MLX.logicalOr(source .== 0, source .== 1)
                precondition(valid.all().item(Bool.self), "Sequence mask values must be 0 or 1")
                if source.asType(.int32).sum().item(Int32.self) == 0 {
                    length = minLength
                    logits = MLXArray.zeros([count])
                } else {
                    logits = MLX.which(
                        source.asType(.bool),
                        MLXArray(Float(0)),
                        MLXArray(-Float.infinity)
                    )
                    length =
                        minLength
                        + Int(MLX.categorical(logits, key: lenKey).item(Int32.self))
                }
            } else {
                precondition(
                    (source .>= 0).all().item(Bool.self), "Probabilities must be non-negative")
                let total = source.asType(.float32).sum().item(Float.self)
                precondition(abs(total - 1) <= 0.000_001, "Sequence probabilities must sum to one")
                logits = MLX.log(source.asType(.float32) + 1e-9)
                length =
                    minLength
                    + Int(MLX.categorical(logits, key: lenKey).item(Int32.self))
            }
        } else {
            length = Int(
                MLX.randInt(low: minLength, high: maxLength + 1, key: lenKey)
                    .scalarValue(Int32.self)
            )
        }
        let values = space.sampleBatch(key: valKey, count: maxLength)

        var maskI32 = [Int32](repeating: 0, count: maxLength)
        if length > 0 {
            for i in 0..<min(length, maxLength) {
                maskI32[i] = 1
            }
        }
        let maskArr = MLXArray(maskI32).asType(.bool)
        return SequenceSample(values: values, mask: maskArr)
    }

    /// Returns `true` if the array can be interpreted as valid sequence values.
    public func contains(_ x: MLXArray) -> Bool {
        if x.shape.count < 1 { return false }
        if x.shape[0] != maxLength { return false }
        if Array(x.shape.dropFirst()) != elementShape { return false }
        return true
    }

    /// Returns `true` if shapes match, the mask is a valid prefix mask, and all unmasked elements are contained in `space`.
    public func containsSequence(_ x: SequenceSample) -> Bool {
        if x.mask.shape != [maxLength] { return false }
        if x.values.shape.count < 1 { return false }
        if x.values.shape[0] != maxLength { return false }
        if Array(x.values.shape.dropFirst()) != elementShape { return false }

        let maskVals = x.mask.asType(.bool).asArray(Bool.self)
        var prefixCount = 0
        while prefixCount < maskVals.count && maskVals[prefixCount] {
            prefixCount += 1
        }
        for i in prefixCount..<maskVals.count {
            if maskVals[i] { return false }
        }

        let d = space.dtype ?? .float32
        if d != .float32 && d != .int32 {
            return false
        }

        let flat = x.values.asType(d).reshaped([maxLength, elementCount])

        if d == .float32 {
            let allVals = flat.asArray(Float.self)
            for i in 0..<prefixCount {
                let start = i * elementCount
                let end = start + elementCount
                let row = MLXArray(Array(allVals[start..<end])).reshaped(elementShape).asType(
                    .float32)
                if !space.contains(row) { return false }
            }
            return true
        }

        let allVals = flat.asArray(Int32.self)
        for i in 0..<prefixCount {
            let start = i * elementCount
            let end = start + elementCount
            let row = MLXArray(Array(allVals[start..<end])).reshaped(elementShape).asType(.int32)
            if !space.contains(row) { return false }
        }
        return true
    }
}
