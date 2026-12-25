import MLX

/// A serializable description of a ``Space``.
///
/// Checkpoints store descriptors so algorithms can rebuild their spaces when loading,
/// without a live environment.
public struct SpaceDescriptor: Codable, Sendable, Equatable {
    /// Spaces that can be serialized and reconstructed.
    public enum Kind: String, Codable, Sendable {
        case box
        case discrete
        case multiDiscrete
        case multiBinary
        case text
        case tuple
        case dict
    }

    /// Encoded space family.
    public let kind: Kind
    /// The shape, for spaces that have one.
    public let shape: [Int]?
    /// The lower bounds of a box.
    public let low: [Float]?
    /// The upper bounds of a box.
    public let high: [Float]?
    /// The data type name.
    public let dtype: String?
    /// The size of a discrete space.
    public let n: Int?
    /// The start of a discrete space.
    public let start: Int?
    /// The sizes of a multi-discrete space.
    public let nvec: [Int]?
    /// The starts of a multi-discrete space, or `nil` when they are all 0.
    public let starts: [Int]?
    /// The shortest length of a text space.
    public let minLength: Int?
    /// The longest length of a text space.
    public let maxLength: Int?
    /// The characters of a text space.
    public let charset: String?
    /// The sub-spaces of a tuple space.
    public let tupleItems: [SpaceDescriptor]?
    /// The sub-spaces of a dictionary space.
    public let dictItems: [String: SpaceDescriptor]?

    /// Creates a descriptor. Fields that do not apply to `kind` stay `nil`.
    public init(
        kind: Kind,
        shape: [Int]? = nil,
        low: [Float]? = nil,
        high: [Float]? = nil,
        dtype: String? = nil,
        n: Int? = nil,
        start: Int? = nil,
        nvec: [Int]? = nil,
        starts: [Int]? = nil,
        minLength: Int? = nil,
        maxLength: Int? = nil,
        charset: String? = nil,
        tupleItems: [SpaceDescriptor]? = nil,
        dictItems: [String: SpaceDescriptor]? = nil
    ) {
        self.kind = kind
        self.shape = shape
        self.low = low
        self.high = high
        self.dtype = dtype
        self.n = n
        self.start = start
        self.nvec = nvec
        self.starts = starts
        self.minLength = minLength
        self.maxLength = maxLength
        self.charset = charset
        self.tupleItems = tupleItems
        self.dictItems = dictItems
    }

    /// Builds a descriptor from a concrete Gymnazo ``Space`` value.
    public static func from(space: any Space) throws -> SpaceDescriptor {
        if let erased = space as? AnySpace {
            return try from(space: erased.base)
        }
        if let box = boxSpace(from: space) {
            let boxShape = box.shape ?? box.low.shape
            let d = try encodeDType(box.dtype ?? .float32)
            let low = box.low.asType(.float32).reshaped([-1]).asArray(Float.self)
            let high = box.high.asType(.float32).reshaped([-1]).asArray(Float.self)
            return SpaceDescriptor(
                kind: .box,
                shape: boxShape,
                low: low,
                high: high,
                dtype: d
            )
        }
        if let discrete = space as? Discrete {
            return SpaceDescriptor(
                kind: .discrete,
                n: discrete.n,
                start: discrete.start
            )
        }
        if let multiDiscrete = space as? MultiDiscrete {
            let nvecShape = multiDiscrete.shape
            let nvec = multiDiscrete.nvec.asType(.int32).reshaped([-1]).asArray(Int32.self).map {
                Int($0)
            }
            let starts = multiDiscrete.start.reshaped([-1]).asArray(Int32.self).map { Int($0) }
            return SpaceDescriptor(
                kind: .multiDiscrete,
                shape: nvecShape,
                nvec: nvec,
                starts: starts.contains { $0 != 0 } ? starts : nil
            )
        }
        if let multiBinary = space as? MultiBinary {
            guard let shape = multiBinary.shape else {
                throw PersistenceError.invalidCheckpoint(
                    "Cannot serialize MultiBinary without shape"
                )
            }
            return SpaceDescriptor(kind: .multiBinary, shape: shape)
        }
        if let text = space as? TextSpace {
            return SpaceDescriptor(
                kind: .text,
                minLength: text.minLength,
                maxLength: text.maxLength,
                charset: String(text.charset)
            )
        }
        if let tuple = space as? Tuple {
            let items = try tuple.spaces.map { try from(space: $0) }
            return SpaceDescriptor(kind: .tuple, tupleItems: items)
        }
        if let dict = space as? Dict {
            var items: [String: SpaceDescriptor] = [:]
            for (key, value) in dict.spaces {
                items[key] = try from(space: value)
            }
            return SpaceDescriptor(kind: .dict, dictItems: items)
        }
        throw PersistenceError.invalidCheckpoint(
            "Unsupported space for serialization: \(type(of: space))"
        )
    }

    /// Reconstructs a concrete Gymnazo ``Space`` from this descriptor.
    public func makeSpace() throws -> any Space {
        switch kind {
        case .box:
            guard let shape, let low, let high else {
                throw PersistenceError.invalidCheckpoint("Invalid Box descriptor")
            }
            guard low.count == high.count else {
                throw PersistenceError.invalidCheckpoint("Mismatched Box low/high lengths")
            }
            let expectedCount = shape.reduce(1, *)
            guard low.count == expectedCount else {
                throw PersistenceError.invalidCheckpoint("Invalid Box descriptor shape")
            }
            let targetDType = try decodeDType(dtype ?? "float32")
            let lowArray = MLXArray(low).reshaped(shape).asType(targetDType)
            let highArray = MLXArray(high).reshaped(shape).asType(targetDType)
            return Box(low: lowArray, high: highArray, dtype: targetDType)
        case .discrete:
            guard let n else {
                throw PersistenceError.invalidCheckpoint("Invalid Discrete descriptor")
            }
            return Discrete(n: n, start: start ?? 0)
        case .multiDiscrete:
            guard let nvec else {
                throw PersistenceError.invalidCheckpoint("Invalid MultiDiscrete descriptor")
            }
            let starts = starts ?? [Int](repeating: 0, count: nvec.count)
            guard starts.count == nvec.count else {
                throw PersistenceError.invalidCheckpoint("Invalid MultiDiscrete descriptor starts")
            }
            if let shape {
                let expectedCount = shape.reduce(1, *)
                guard expectedCount == nvec.count else {
                    throw PersistenceError.invalidCheckpoint(
                        "Invalid MultiDiscrete descriptor shape"
                    )
                }
                return MultiDiscrete(
                    MLXArray(nvec).reshaped(shape), start: MLXArray(starts).reshaped(shape))
            }
            return MultiDiscrete(nvec, start: starts)
        case .multiBinary:
            guard let shape else {
                throw PersistenceError.invalidCheckpoint("Invalid MultiBinary descriptor")
            }
            return MultiBinary(shape: shape)
        case .text:
            guard let minLength, let maxLength, let charset else {
                throw PersistenceError.invalidCheckpoint("Invalid Text descriptor")
            }
            return TextSpace(
                minLength: minLength,
                maxLength: maxLength,
                charset: Array(charset)
            )
        case .tuple:
            guard let tupleItems else {
                throw PersistenceError.invalidCheckpoint("Invalid Tuple descriptor")
            }
            var spaces: [any Space] = []
            spaces.reserveCapacity(tupleItems.count)
            for item in tupleItems {
                spaces.append(try item.makeSpace())
            }
            return Tuple(spaces)
        case .dict:
            guard let dictItems else {
                throw PersistenceError.invalidCheckpoint("Invalid Dict descriptor")
            }
            var spaces: [String: any Space] = [:]
            for (key, descriptor) in dictItems {
                spaces[key] = try descriptor.makeSpace()
            }
            return Dict(spaces)
        }
    }
}

extension SpaceDescriptor {
    /// Whether a network built for `other` can use weights trained for this space.
    ///
    /// Bounds and starts are ignored. The kind, shape, data type and sizes must match.
    public func isStructurallyCompatible(with other: SpaceDescriptor) -> Bool {
        guard kind == other.kind, shape == other.shape, dtype == other.dtype,
            n == other.n, nvec == other.nvec
        else { return false }

        let items = tupleItems ?? []
        let otherItems = other.tupleItems ?? []
        guard items.count == otherItems.count,
            zip(items, otherItems).allSatisfy({ $0.isStructurallyCompatible(with: $1) })
        else { return false }

        let entries = dictItems ?? [:]
        let otherEntries = other.dictItems ?? [:]
        return entries.count == otherEntries.count
            && entries.allSatisfy { key, value in
                otherEntries[key].map { value.isStructurallyCompatible(with: $0) } ?? false
            }
    }

    /// Throws when an environment's space does not fit the stored one. Checkpoints without a
    /// stored space pass.
    static func requireCompatible(
        stored: SpaceDescriptor?,
        environment: SpaceDescriptor,
        role: String
    ) throws {
        guard let stored, !stored.isStructurallyCompatible(with: environment) else { return }
        throw PersistenceError.invalidCheckpoint(
            "The checkpoint's \(role) space, \(stored.summary), does not match the environment's, "
                + "\(environment.summary).")
    }

    /// Returns the spaces to rebuild a saved agent with.
    ///
    /// They come from `env` when there is one, because its bounds can differ from the saved ones.
    ///
    /// - Throws: ``PersistenceError/invalidCheckpoint(_:)`` when `env` does not fit the stored
    ///   spaces, or when neither has them.
    static func resolve(
        storedObservation: SpaceDescriptor?,
        storedAction: SpaceDescriptor?,
        env: (any Env)?
    ) throws -> (observation: SpaceDescriptor, action: SpaceDescriptor) {
        guard let env else {
            guard let storedObservation, let storedAction else {
                throw PersistenceError.invalidCheckpoint(
                    "An older version of Gymnazo saved this checkpoint without the agent's spaces. "
                        + "Pass the environment it was trained on to load it.")
            }
            return (storedObservation, storedAction)
        }
        let observation = try from(space: env.observationSpace)
        let action = try from(space: env.actionSpace)
        try requireCompatible(
            stored: storedObservation, environment: observation, role: "observation")
        try requireCompatible(stored: storedAction, environment: action, role: "action")
        return (observation, action)
    }

    private var summary: String {
        var parts = [kind.rawValue]
        if let shape { parts.append("shape \(shape)") }
        if let dtype { parts.append(dtype) }
        if let n { parts.append("n \(n)") }
        if let nvec { parts.append("nvec \(nvec)") }
        if let tupleItems {
            parts.append("[" + tupleItems.map(\.summary).joined(separator: ", ") + "]")
        }
        if let dictItems {
            let entries = dictItems.sorted { $0.key < $1.key }
                .map { "\($0.key): \($0.value.summary)" }
            parts.append("[" + entries.joined(separator: ", ") + "]")
        }
        return parts.joined(separator: " ")
    }
}

private func encodeDType(_ dtype: DType) throws -> String {
    if dtype == .float32 { return "float32" }
    if dtype == .float16 { return "float16" }
    if dtype == .bfloat16 { return "bfloat16" }
    if dtype == .int32 { return "int32" }
    if dtype == .int64 { return "int64" }
    if dtype == .uint8 { return "uint8" }
    if dtype == .bool { return "bool" }
    throw PersistenceError.invalidCheckpoint("Unsupported dtype: \(dtype)")
}

private func decodeDType(_ rawValue: String) throws -> DType {
    switch rawValue {
    case "float16": return .float16
    case "bfloat16": return .bfloat16
    case "float32": return .float32
    case "int32": return .int32
    case "int64": return .int64
    case "uint8": return .uint8
    case "bool": return .bool
    default:
        throw PersistenceError.invalidCheckpoint("Unsupported dtype raw value: \(rawValue)")
    }
}
