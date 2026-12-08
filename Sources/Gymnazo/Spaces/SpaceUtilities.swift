import MLX

// Gymnasium's `gymnasium.vector.utils` space helpers: batch_space, iterate,
// concatenate and create_empty_array.
//
// Batched samples use the structured form that ``flatten(space:sample:)`` takes:
// `MLXArray` for tensor spaces, `[Any]` for ``Tuple`` and `[String: Any]` for ``Dict``.
// Tensor spaces stack along a new leading axis. ``TextSpace``, ``SequenceSpace``,
// ``Graph``, ``OneOf`` and other spaces batch as `n` independent copies, so their
// batched samples are `[Any]` arrays of single samples.

private func isStackedSpace(_ space: any Space) -> Bool {
    space is Box || space is Discrete || space is MultiDiscrete || space is MultiBinary
}

private func sampleTypeError(_ operation: String, expected: String, actual: Any) -> GymnazoError {
    GymnazoError.invalidSampleType(
        operation: operation,
        expected: expected,
        actual: String(describing: type(of: actual))
    )
}

/// Returns the space of `n` stacked samples from `space` (Gymnasium's `batch_space`).
///
/// - ``Box`` becomes a ``Box`` of shape `[n] + shape` with tiled bounds.
/// - ``Discrete`` becomes a ``MultiDiscrete`` of `n` equal dimensions.
/// - ``MultiDiscrete`` and ``MultiBinary`` gain a leading `n` dimension.
/// - ``Tuple`` and ``Dict`` batch each sub-space.
/// - Any other space becomes a ``Tuple`` of `n` copies.
///
/// - Parameters:
///   - space: The single-environment space.
///   - n: The batch size. Must be positive.
/// - Returns: The batched space.
public func batchSpace(_ space: any Space, n: Int) -> any Space {
    precondition(n > 0, "batchSpace requires a positive batch size")
    if let erased = space as? AnySpace {
        return batchSpace(erased.base, n: n)
    }
    switch space {
    case let box as Box:
        return batchedBox(space: box, numEnvs: n)
    case let discrete as Discrete:
        return MultiDiscrete(
            [Int](repeating: discrete.n, count: n),
            start: [Int](repeating: discrete.start, count: n)
        )
    case let multiDiscrete as MultiDiscrete:
        let shape = [n] + (multiDiscrete.shape ?? [])
        return MultiDiscrete(
            MLX.broadcast(multiDiscrete.nvec.expandedDimensions(axis: 0), to: shape),
            start: MLX.broadcast(multiDiscrete.start.expandedDimensions(axis: 0), to: shape)
        )
    case let multiBinary as MultiBinary:
        return MultiBinary(shape: [n] + (multiBinary.shape ?? []))
    case let tuple as Tuple:
        return Tuple(tuple.spaces.map { batchSpace($0, n: n) })
    case let dict as Dict:
        return Dict(dict.spaces.mapValues { batchSpace($0, n: n) })
    default:
        return Tuple([any Space](repeating: space, count: n))
    }
}

/// Splits a batched sample into its per-environment samples (Gymnasium's `iterate`).
///
/// - Parameters:
///   - space: The single-environment space.
///   - items: A batched sample, as produced by ``concatenate(space:items:)``.
/// - Returns: One sample per environment, in order.
/// - Throws: If `items` does not have the batched form for `space`.
public func iterate(space: any Space, items: Any) throws -> [Any] {
    if let erased = space as? AnySpace {
        return try iterate(space: erased.base, items: items)
    }
    if isStackedSpace(space) {
        guard let array = items as? MLXArray, array.ndim >= 1 else {
            throw sampleTypeError("iterate", expected: "batched MLXArray", actual: items)
        }
        return (0..<array.dim(0)).map { index -> Any in
            space is Discrete ? array[index].reshaped([1]) : array[index]
        }
    }
    if let tuple = space as? Tuple {
        guard let parts = items as? [Any], parts.count == tuple.spaces.count else {
            throw sampleTypeError("iterate.tuple", expected: "[Any]", actual: items)
        }
        let columns = try zip(tuple.spaces, parts).map { try iterate(space: $0, items: $1) }
        return try transpose(columns, operation: "iterate.tuple").map { $0 as Any }
    }
    if let dict = space as? Dict {
        guard let parts = items as? [String: Any] else {
            throw sampleTypeError("iterate.dict", expected: "[String: Any]", actual: items)
        }
        let keys = dict.spaces.keys.sorted()
        let columns = try keys.map { key -> [Any] in
            guard let part = parts[key] else { throw GymnazoError.missingSampleKey(key) }
            return try iterate(space: dict.spaces[key]!, items: part)
        }
        return try transpose(columns, operation: "iterate.dict").map { row -> Any in
            Dictionary(uniqueKeysWithValues: zip(keys, row))
        }
    }
    guard let copies = items as? [Any] else {
        throw sampleTypeError("iterate", expected: "[Any]", actual: items)
    }
    return copies
}

/// Joins per-environment samples into one batched sample (Gymnasium's `concatenate`).
///
/// - Parameters:
///   - space: The single-environment space.
///   - items: One sample per environment, in order.
/// - Returns: The batched sample, a member of `batchSpace(space, n: items.count)`.
/// - Throws: If an item does not have the sample form for `space`.
public func concatenate(space: any Space, items: [Any]) throws -> Any {
    if let erased = space as? AnySpace {
        return try concatenate(space: erased.base, items: items)
    }
    if isStackedSpace(space) {
        let arrays = try items.map { item -> MLXArray in
            guard let array = item as? MLXArray else {
                throw sampleTypeError("concatenate", expected: "MLXArray", actual: item)
            }
            return space is Discrete ? array.reshaped([]) : array
        }
        let elementShape = space is Discrete ? [] : (space.shape ?? [])
        guard !arrays.isEmpty else {
            return MLX.zeros([0] + elementShape, dtype: space.dtype ?? .float32)
        }
        return MLX.stacked(arrays)
    }
    if let tuple = space as? Tuple {
        let rows = try items.map { item -> [Any] in
            guard let row = item as? [Any], row.count == tuple.spaces.count else {
                throw sampleTypeError("concatenate.tuple", expected: "[Any]", actual: item)
            }
            return row
        }
        return try tuple.spaces.indices.map { column -> Any in
            try concatenate(space: tuple.spaces[column], items: rows.map { $0[column] })
        }
    }
    if let dict = space as? Dict {
        let rows = try items.map { item -> [String: Any] in
            guard let row = item as? [String: Any] else {
                throw sampleTypeError("concatenate.dict", expected: "[String: Any]", actual: item)
            }
            return row
        }
        var out: [String: Any] = [:]
        for (key, subspace) in dict.spaces {
            out[key] = try concatenate(
                space: subspace,
                items: try rows.map { row in
                    guard let value = row[key] else { throw GymnazoError.missingSampleKey(key) }
                    return value
                }
            )
        }
        return out
    }
    return items
}

/// Returns a batched sample of `n` zero-filled samples (Gymnasium's `create_empty_array`).
///
/// Tensor spaces are filled with zeros, as in Gymnasium, even where zero is outside
/// the space. ``TextSpace`` samples are empty strings (all `-1` padding),
/// ``SequenceSpace`` samples have no valid items, ``Graph`` samples have no nodes or
/// edges, and ``OneOf`` samples pick sub-space `0`.
///
/// - Parameters:
///   - space: The single-environment space.
///   - n: The batch size.
/// - Returns: A batched sample with the same structure as ``concatenate(space:items:)``.
public func createEmptyArray(space: any Space, n: Int = 1) -> Any {
    precondition(n >= 0, "createEmptyArray requires a non-negative batch size")
    let empty = emptySample(space)
    // Every item has the form `concatenate` expects, so it cannot throw.
    return try! concatenate(space: space, items: [Any](repeating: empty, count: n))
}

private func emptySample(_ space: any Space) -> Any {
    if let erased = space as? AnySpace {
        return emptySample(erased.base)
    }
    if let text = space as? TextSpace {
        return MLX.full([text.maxLength], values: MLXArray(Int32(-1)))
    }
    if isStackedSpace(space) {
        return MLX.zeros(space.shape ?? [], dtype: space.dtype ?? .float32)
    }
    if let tuple = space as? Tuple {
        return tuple.spaces.map(emptySample)
    }
    if let dict = space as? Dict {
        return dict.spaces.mapValues(emptySample)
    }
    if let oneOf = space as? OneOf {
        return OneOfSample(index: 0, value: emptySample(oneOf.spaces[0]))
    }
    if let sequence = space as? any AnySequenceSpace {
        return SequenceSample(
            values: MLX.zeros(
                [sequence.maxLength] + featureShape(sequence.elementSpace),
                dtype: sequence.elementSpace.dtype ?? .float32
            ),
            mask: MLX.zeros([sequence.maxLength], dtype: .bool)
        )
    }
    if let graph = space as? any AnyGraphSpace {
        return GraphSample(
            nodes: MLX.zeros(
                [graph.maxNodes] + featureShape(graph.nodeSpaceAny),
                dtype: graph.nodeSpaceAny.dtype ?? .float32
            ),
            edges: MLX.zeros(
                [graph.maxEdges] + featureShape(graph.edgeSpaceAny),
                dtype: graph.edgeSpaceAny.dtype ?? .float32
            ),
            edgeLinks: MLX.full([graph.maxEdges, 2], values: MLXArray(Int32(-1))),
            nodeMask: MLX.zeros([graph.maxNodes], dtype: .bool),
            edgeMask: MLX.zeros([graph.maxEdges], dtype: .bool)
        )
    }
    if let shape = space.shape {
        return MLX.zeros(shape, dtype: space.dtype ?? .float32)
    }
    return MLX.zeros([0], dtype: .float32)
}

private func featureShape(_ space: any Space) -> [Int] {
    space.shape ?? packedElementCount(of: space).map { [$0] } ?? []
}

private func transpose(_ columns: [[Any]], operation: String) throws -> [[Any]] {
    guard let count = columns.first?.count else { return [] }
    guard columns.allSatisfy({ $0.count == count }) else {
        throw GymnazoError.invalidState("\(operation): batched parts have different lengths.")
    }
    return (0..<count).map { row in columns.map { $0[row] } }
}
