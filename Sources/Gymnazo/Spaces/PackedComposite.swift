import MLX

/// Returns how many scalars a space contributes to a packed ``Dict`` or ``Tuple`` sample.
///
/// - Parameter space: The sub-space to measure.
/// - Returns: The packed element count, or `nil` for spaces without a fixed size.
func packedElementCount(of space: any Space) -> Int? {
    if let erased = space as? AnySpace {
        return packedElementCount(of: erased.base)
    }
    if let dict = space as? Dict {
        return packedElementCount(of: dict.spaces.keys.sorted().map { dict.spaces[$0]! })
    }
    if let tuple = space as? Tuple {
        return packedElementCount(of: tuple.spaces)
    }
    if let oneOf = space as? OneOf {
        return oneOf.packedSize
    }
    return space.shape?.reduce(1, *)
}

/// Returns the total packed element count of ordered sub-spaces.
///
/// - Parameter spaces: The ordered sub-spaces.
/// - Returns: The summed element count, or `nil` when any sub-space has no fixed size.
func packedElementCount(of spaces: [any Space]) -> Int? {
    var total = 0
    for space in spaces {
        guard let count = packedElementCount(of: space) else { return nil }
        total += count
    }
    return total
}

/// Returns whether a packed array splits into valid samples of the ordered sub-spaces.
///
/// Packing concatenates sub-samples, so MLX promotes integer parts to the widest
/// dtype present. Integer sub-spaces therefore accept integral floating values,
/// which are cast back to the sub-space dtype before the membership check.
///
/// - Parameters:
///   - x: The packed sample.
///   - spaces: The ordered sub-spaces.
/// - Returns: `true` when every slice belongs to its sub-space and no elements are left over.
func packedContains(_ x: MLXArray, spaces: [any Space]) -> Bool {
    let flat = x.reshaped([-1])
    var offset = 0
    for space in spaces {
        guard let size = packedElementCount(of: space), offset + size <= flat.size else {
            return false
        }
        let slice = flat[offset..<(offset + size)]
        guard packedSliceContains(slice, space: space) else { return false }
        offset += size
    }
    return offset == flat.size
}

/// Returns whether one flat slice of a packed sample belongs to a sub-space.
///
/// - Parameters:
///   - slice: The flat slice holding the sub-sample.
///   - space: The sub-space the slice should belong to.
/// - Returns: `true` when the reshaped and dtype-restored slice belongs to the space.
func packedSliceContains(_ slice: MLXArray, space: any Space) -> Bool {
    if let erased = space as? AnySpace {
        return packedSliceContains(slice, space: erased.base)
    }
    if space is Dict || space is Tuple || space is OneOf {
        return space.contains(slice)
    }
    guard let shape = space.shape else { return false }
    var value = slice.reshaped(shape)
    if let target = space.dtype, target.isInteger, !value.dtype.isInteger, value.dtype != .bool {
        let integral = MLX.logicalAnd(
            MLX.floor(value) .== value,
            MLX.abs(value) .< Float(Int32.max)
        )
        guard integral.all().item(Bool.self) else { return false }
        value = value.asType(target)
    }
    return space.contains(value)
}

/// Samples `count` packed rows from a space, as a `[count, packedSize]` float32 tensor.
///
/// - Parameters:
///   - space: The space to sample from.
///   - key: The random key.
///   - count: The number of rows.
/// - Returns: One packed sample per row.
func packedSampleBatch(_ space: any Space, key: MLXArray, count: Int) -> MLXArray {
    precondition(count >= 0, "count must be non-negative")
    guard let width = packedElementCount(of: space) else {
        fatalError("\(type(of: space)) has no fixed packed size")
    }
    guard count > 0 else { return MLX.zeros([0, width], dtype: .float32) }
    let keys = MLX.split(key: key, into: count)
    let rows = keys.map { rowKey in
        space.sample(key: rowKey, mask: nil, probability: nil).reshaped([-1]).asType(.float32)
    }
    return MLX.stacked(rows)
}

/// Splits a packed sample into its structured form.
///
/// ``Dict`` becomes `[String: Any]`, ``Tuple`` becomes `[Any]`, ``OneOf`` becomes
/// ``OneOfSample``, and leaf spaces become arrays reshaped and cast to their own
/// shape and dtype. This is the sample form ``flatten(space:sample:)`` takes.
///
/// - Parameters:
///   - packed: The packed sample.
///   - space: The space the sample belongs to.
/// - Returns: The structured sample.
/// - Throws: If the space or sample size is unsupported.
public func unpackSample(_ packed: MLXArray, space: any Space) throws -> Any {
    if let erased = space as? AnySpace {
        return try unpackSample(packed, space: erased.base)
    }
    let flat = packed.reshaped([-1])
    guard let expected = packedElementCount(of: space), expected == flat.size else {
        throw GymnazoError.invalidSampleCount(
            operation: "unpackSample",
            expected: packedElementCount(of: space) ?? -1,
            actual: flat.size
        )
    }
    if let dict = space as? Dict {
        var out: [String: Any] = [:]
        var offset = 0
        for key in dict.spaces.keys.sorted() {
            let sub = dict.spaces[key]!
            let size = packedElementCount(of: sub)!
            out[key] = try unpackSample(flat[offset..<(offset + size)], space: sub)
            offset += size
        }
        return out
    }
    if let tuple = space as? Tuple {
        var out: [Any] = []
        var offset = 0
        for sub in tuple.spaces {
            let size = packedElementCount(of: sub)!
            out.append(try unpackSample(flat[offset..<(offset + size)], space: sub))
            offset += size
        }
        return out
    }
    if let oneOf = space as? OneOf {
        let index = Int(flat[0].asType(.float32).item(Float.self))
        guard oneOf.spaces.indices.contains(index) else {
            throw GymnazoError.invalidState("The packed one-of index is out of range.")
        }
        let sub = oneOf.spaces[index]
        let size = packedElementCount(of: sub)!
        return OneOfSample(index: index, value: try unpackSample(flat[1..<(1 + size)], space: sub))
    }
    var value = flat.reshaped(space.shape!)
    if let dtype = space.dtype, value.dtype != dtype {
        value = value.asType(dtype)
    }
    return value
}

/// Packs a structured sample into a flat float32 vector; the inverse of ``unpackSample(_:space:)``.
///
/// - Parameters:
///   - sample: The structured sample.
///   - space: The space the sample belongs to.
/// - Returns: The packed vector.
/// - Throws: If the sample does not match the space structure.
public func packSample(_ sample: Any, space: any Space) throws -> MLXArray {
    if let erased = space as? AnySpace {
        return try packSample(sample, space: erased.base)
    }
    if let dict = space as? Dict {
        guard let values = sample as? [String: Any] else {
            throw GymnazoError.invalidSampleType(
                operation: "packSample.dict", expected: "[String: Any]",
                actual: String(describing: type(of: sample)))
        }
        let parts = try dict.spaces.keys.sorted().map { key -> MLXArray in
            guard let value = values[key] else { throw GymnazoError.missingSampleKey(key) }
            return try packSample(value, space: dict.spaces[key]!)
        }
        return parts.isEmpty ? MLX.zeros([0], dtype: .float32) : MLX.concatenated(parts)
    }
    if let tuple = space as? Tuple {
        guard let values = sample as? [Any], values.count == tuple.spaces.count else {
            throw GymnazoError.invalidSampleType(
                operation: "packSample.tuple", expected: "[Any]",
                actual: String(describing: type(of: sample)))
        }
        let parts = try zip(values, tuple.spaces).map { try packSample($0, space: $1) }
        return parts.isEmpty ? MLX.zeros([0], dtype: .float32) : MLX.concatenated(parts)
    }
    if let oneOf = space as? OneOf {
        guard let value = sample as? OneOfSample, oneOf.spaces.indices.contains(value.index) else {
            throw GymnazoError.invalidSampleType(
                operation: "packSample.oneOf", expected: "OneOfSample",
                actual: String(describing: type(of: sample)))
        }
        return oneOf.pack(
            index: value.index,
            value: try packSample(value.value, space: oneOf.spaces[value.index])
        )
    }
    guard let array = sample as? MLXArray else {
        throw GymnazoError.invalidSampleType(
            operation: "packSample", expected: "MLXArray",
            actual: String(describing: type(of: sample)))
    }
    return array.reshaped([-1]).asType(.float32)
}

extension Dict: TensorSpace {
    /// Samples `count` packed rows as a `[count, packedSize]` float32 tensor.
    public func sampleBatch(key: MLXArray, count: Int) -> MLXArray {
        packedSampleBatch(self, key: key, count: count)
    }
}

extension Tuple: TensorSpace {
    /// Samples `count` packed rows as a `[count, packedSize]` float32 tensor.
    public func sampleBatch(key: MLXArray, count: Int) -> MLXArray {
        packedSampleBatch(self, key: key, count: count)
    }
}

extension OneOf: TensorSpace {
    /// Samples `count` packed rows as a `[count, packedSize]` float32 tensor.
    public func sampleBatch(key: MLXArray, count: Int) -> MLXArray {
        packedSampleBatch(self, key: key, count: count)
    }
}

extension Discrete: TensorSpace {
    /// Samples `count` values as a `[count, 1]` int32 tensor.
    public func sampleBatch(key: MLXArray, count: Int) -> MLXArray {
        precondition(count >= 0, "count must be non-negative")
        return MLX.randInt(
            low: MLXArray(Int32(start)),
            high: MLXArray(Int32(start + n)),
            [count, 1],
            key: key
        ).asType(.int32)
    }
}
