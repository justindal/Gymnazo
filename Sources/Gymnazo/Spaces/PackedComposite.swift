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
