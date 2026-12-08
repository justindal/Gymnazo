//
// SpaceJSON.swift
//

import MLX

/// JSON round trip for samples of the MLX spaces, like Gymnasium's
/// `Space.to_jsonable` and `Space.from_jsonable`.
///
/// The JSON matches Gymnasium's shapes: a ``Discrete`` sample is a number, a
/// ``Box``, ``MultiDiscrete`` or ``MultiBinary`` sample is a nested array, a
/// ``TextSpace`` sample is a string, a ``Tuple`` is an array and a ``Dict`` is
/// an object keyed like the space.
///
/// ``SequenceSpace`` and ``Graph`` samples are padded MLX arrays that lose their
/// length, so they are not supported here; use the typed value spaces, whose
/// ``SpaceValueConvertible/toJSONable(_:)`` covers them.
extension Space {
    /// Encodes one sample as JSON.
    ///
    /// - Parameter sample: A sample of this space.
    /// - Returns: The JSON form of the sample.
    /// - Throws: If the space is unsupported or the sample doesn't fit its shape.
    public func toJSONable(_ sample: MLXArray) throws -> JSONValue {
        try SpaceJSON.encode(sample, in: self)
    }

    /// Decodes one sample from JSON written by ``toJSONable(_:)``.
    ///
    /// - Parameter json: The JSON form of a sample.
    /// - Returns: The sample as an MLXArray, with the layout ``sample(key:)`` returns.
    /// - Throws: If the space is unsupported or the JSON doesn't fit it.
    public func fromJSONable(_ json: JSONValue) throws -> MLXArray {
        try SpaceJSON.decode(json, in: self)
    }

    /// Encodes several samples, in order.
    public func toJSONable(samples: [MLXArray]) throws -> [JSONValue] {
        try samples.map { try toJSONable($0) }
    }

    /// Decodes several samples, in order.
    public func fromJSONable(samples: [JSONValue]) throws -> [MLXArray] {
        try samples.map { try fromJSONable($0) }
    }
}

enum SpaceJSON {
    static func encode(_ sample: MLXArray, in space: any Space) throws -> JSONValue {
        switch space {
        case let erased as AnySpace:
            return try encode(sample, in: erased.base)
        case is Discrete:
            guard sample.size == 1 else { throw mismatch(space) }
            return .int(Int(sample.asType(.int64).reshaped([-1]).asArray(Int64.self)[0]))
        case let text as TextSpace:
            let indices = sample.asType(.int32).reshaped([-1]).asArray(Int32.self)
            var characters: [Character] = []
            for index in indices where index >= 0 {
                guard Int(index) < text.charset.count else { throw mismatch(space) }
                characters.append(text.charset[Int(index)])
            }
            return .string(String(characters))
        case let tuple as Tuple:
            let parts = try split(sample, into: tuple.spaces, space: space)
            return .array(try zip(parts, tuple.spaces).map { try encode($0, in: $1) })
        case let dict as Dict:
            let keys = dict.spaces.keys.sorted()
            let parts = try split(sample, into: keys.map { dict.spaces[$0]! }, space: space)
            var object: [String: JSONValue] = [:]
            for (key, part) in zip(keys, parts) {
                object[key] = try encode(part, in: dict.spaces[key]!)
            }
            return .object(object)
        case is Box, is MultiDiscrete, is MultiBinary:
            guard let shape = space.shape, sample.size == shape.reduce(1, *) else {
                throw mismatch(space)
            }
            return try nested(scalars(sample, dtype: space.dtype ?? sample.dtype), shape: shape)
        default:
            throw unsupported(space)
        }
    }

    static func decode(_ json: JSONValue, in space: any Space) throws -> MLXArray {
        switch space {
        case let erased as AnySpace:
            return try decode(json, in: erased.base)
        case let discrete as Discrete:
            guard let value = json.intValue else { throw mismatch(space) }
            let sample = MLXArray([Int32(value)])
            guard discrete.contains(sample) else { throw mismatch(space) }
            return sample
        case let text as TextSpace:
            guard let string = json.stringValue, text.containsString(string) else {
                throw mismatch(space)
            }
            var indices: [Int32] = []
            for character in string {
                guard let index = text.charset.firstIndex(of: character) else { throw mismatch(space) }
                indices.append(Int32(index))
            }
            indices += [Int32](repeating: -1, count: text.maxLength - indices.count)
            return MLXArray(indices)
        case let tuple as Tuple:
            guard let elements = json.arrayValue, elements.count == tuple.spaces.count else {
                throw mismatch(space)
            }
            return try join(zip(elements, tuple.spaces).map { try decode($0, in: $1) })
        case let dict as Dict:
            guard let object = json.objectValue, Set(object.keys) == Set(dict.spaces.keys) else {
                throw mismatch(space)
            }
            return try join(dict.spaces.keys.sorted().map { try decode(object[$0]!, in: dict.spaces[$0]!) })
        case is Box, is MultiDiscrete, is MultiBinary:
            guard let shape = space.shape else { throw mismatch(space) }
            var flat: [JSONValue] = []
            guard try flatten(json, into: &flat) == shape, !flat.isEmpty || shape.contains(0) else {
                throw mismatch(space)
            }
            let dtype = space.dtype ?? .float32
            let array: MLXArray
            if dtype.isInteger || dtype == .bool {
                let values = try flat.map { value -> Int32 in
                    if let bool = value.boolValue { return bool ? 1 : 0 }
                    guard let int = value.intValue, let narrowed = Int32(exactly: int) else {
                        throw mismatch(space)
                    }
                    return narrowed
                }
                array = MLXArray(values).reshaped(shape).asType(dtype)
            } else {
                let values = try flat.map { value -> Float in
                    guard let double = value.doubleValue else { throw mismatch(space) }
                    return Float(double)
                }
                array = MLXArray(values).reshaped(shape).asType(dtype)
            }
            guard space.contains(array) else { throw mismatch(space) }
            return array
        default:
            throw unsupported(space)
        }
    }

    /// The number of scalars in one flattened sample, as ``Tuple`` and ``Dict`` lay them out.
    static func flatSize(of space: any Space) -> Int? {
        switch space {
        case let erased as AnySpace:
            return flatSize(of: erased.base)
        case let tuple as Tuple:
            return sum(tuple.spaces.map(flatSize(of:)))
        case let dict as Dict:
            return sum(dict.spaces.values.map(flatSize(of:)))
        case is Discrete, is Box, is MultiDiscrete, is MultiBinary, is TextSpace:
            return space.shape?.reduce(1, *)
        default:
            return nil
        }
    }

    private static func sum(_ sizes: [Int?]) -> Int? {
        var total = 0
        for size in sizes {
            guard let size else { return nil }
            total += size
        }
        return total
    }

    /// Splits a concatenated `Tuple` or `Dict` sample into its parts, restoring each
    /// part's shape and dtype.
    private static func split(_ sample: MLXArray, into spaces: [any Space], space: any Space) throws
        -> [MLXArray]
    {
        let flat = sample.reshaped([-1])
        var offset = 0
        var parts: [MLXArray] = []
        for subspace in spaces {
            guard let size = flatSize(of: subspace), offset + size <= flat.size else {
                throw flatSize(of: subspace) == nil ? unsupported(subspace) : mismatch(space)
            }
            var part = flat[offset..<(offset + size)]
            if let shape = subspace.shape, !(subspace is Tuple), !(subspace is Dict) {
                part = part.reshaped(shape)
            }
            if let dtype = subspace.dtype {
                part = part.asType(dtype)
            }
            parts.append(part)
            offset += size
        }
        guard offset == flat.size else { throw mismatch(space) }
        return parts
    }

    private static func join(_ parts: [MLXArray]) -> MLXArray {
        guard !parts.isEmpty else { return MLXArray([Float]()) }
        return MLX.concatenated(parts.map { $0.flattened() })
    }

    private static func scalars(_ sample: MLXArray, dtype: DType) throws -> [JSONValue] {
        let flat = sample.reshaped([-1])
        if dtype == .bool {
            return flat.asType(.int32).asArray(Int32.self).map { .int(Int($0)) }
        }
        if dtype.isInteger {
            return flat.asType(.int64).asArray(Int64.self).map { .int(Int($0)) }
        }
        return try flat.asType(.float32).asArray(Float.self).map { value in
            try JSONValue.number(Double("\(value)") ?? Double(value))
        }
    }

    private static func nested(_ flat: [JSONValue], shape: [Int]) throws -> JSONValue {
        guard let first = shape.first else { return flat.first ?? .null }
        let rest = Array(shape.dropFirst())
        let stride = rest.reduce(1, *)
        return .array(
            try (0..<first).map { index in
                try nested(Array(flat[(index * stride)..<((index + 1) * stride)]), shape: rest)
            }
        )
    }

    /// Collects the scalars of a nested array in row-major order and returns its shape.
    private static func flatten(_ json: JSONValue, into flat: inout [JSONValue]) throws -> [Int] {
        guard let elements = json.arrayValue else {
            flat.append(json)
            return []
        }
        var innerShape: [Int]? = nil
        for element in elements {
            let shape = try flatten(element, into: &flat)
            if let innerShape, innerShape != shape {
                throw GymnazoError.invalidConfiguration("JSON array is ragged.")
            }
            innerShape = shape
        }
        return [elements.count] + (innerShape ?? [])
    }

    private static func mismatch(_ space: any Space) -> GymnazoError {
        .invalidConfiguration("JSON value doesn't fit \(type(of: space)).")
    }

    private static func unsupported(_ space: any Space) -> GymnazoError {
        .unsupportedSpaceOperation(operation: "toJSONable", spaceType: String(describing: type(of: space)))
    }
}
