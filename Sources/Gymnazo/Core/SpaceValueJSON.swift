//
// SpaceValueJSON.swift
//

/// JSON form of ``SpaceValue``.
///
/// Each value is an object with one key naming its case, for example
/// `{"discrete": 3}`, `{"continuous": {"values": [0.5, 1], "shape": [2]}}` or
/// `{"dictionary": {"position": {"discrete": 2}}}`. The case tag keeps the round
/// trip lossless, so a decoded value equals the encoded one.
extension SpaceValue {
    /// Encodes the value as JSON.
    ///
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` for NaN or infinite numbers.
    public func jsonValue() throws -> JSONValue {
        switch self {
        case .bool(let value):
            return ["bool": .bool(value)]
        case .double(let value):
            return ["double": try .number(value)]
        case .continuous(let values, let shape):
            return ["continuous": try Self.tensorJSON(values.map(Self.floatJSON), shape: shape)]
        case .discrete(let value):
            return ["discrete": .int(value)]
        case .multiDiscrete(let values):
            return ["multiDiscrete": .array(values.map(JSONValue.int))]
        case .multiBinary(let values):
            return ["multiBinary": .array(values.map(JSONValue.bool))]
        case .text(let value):
            return ["text": .string(value)]
        case .tuple(let values):
            return ["tuple": .array(try values.map { try $0.jsonValue() })]
        case .dictionary(let values):
            return ["dictionary": .object(try values.mapValues { try $0.jsonValue() })]
        case .floatTensor(let tensor):
            return ["floatTensor": try Self.tensorJSON(tensor.elements.map(Self.floatJSON), shape: tensor.shape)]
        case .intTensor(let tensor):
            return ["intTensor": Self.tensorJSON(tensor.elements.map(JSONValue.int), shape: tensor.shape)]
        case .boolTensor(let tensor):
            return ["boolTensor": Self.tensorJSON(tensor.elements.map(JSONValue.bool), shape: tensor.shape)]
        case .sequence(let values):
            return ["sequence": .array(try values.map { try $0.jsonValue() })]
        case .graph(let graph):
            return [
                "graph": [
                    "nodes": .array(try graph.nodes.map { try $0.jsonValue() }),
                    "edges": .array(
                        try graph.edges.map { edge -> JSONValue in
                            [
                                "source": .int(edge.source),
                                "target": .int(edge.target),
                                "value": try edge.value.jsonValue(),
                            ]
                        }
                    ),
                ]
            ]
        }
    }

    /// Decodes a value written by ``jsonValue()``.
    ///
    /// - Parameter json: The JSON form of a value.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if the JSON has the wrong form.
    public init(json: JSONValue) throws {
        guard let object = json.objectValue, object.count == 1, let entry = object.first else {
            throw Self.malformed("a single-key object naming the value's case")
        }
        let tag = entry.key
        let body = entry.value
        switch tag {
        case "bool":
            guard let value = body.boolValue else { throw Self.malformed("bool") }
            self = .bool(value)
        case "double":
            guard let value = body.doubleValue else { throw Self.malformed("double") }
            self = .double(value)
        case "continuous":
            let (values, shape) = try Self.tensor(body, tag: tag) { $0.doubleValue.map { Float($0) } }
            self = .continuous(values, shape: shape)
        case "discrete":
            guard let value = body.intValue else { throw Self.malformed("discrete") }
            self = .discrete(value)
        case "multiDiscrete":
            self = .multiDiscrete(try Self.list(body, tag: tag) { $0.intValue })
        case "multiBinary":
            self = .multiBinary(try Self.list(body, tag: tag) { $0.boolValue })
        case "text":
            guard let value = body.stringValue else { throw Self.malformed("text") }
            self = .text(value)
        case "tuple":
            self = .tuple(try Self.list(body, tag: tag) { try SpaceValue(json: $0) })
        case "dictionary":
            guard let members = body.objectValue else { throw Self.malformed("dictionary") }
            self = .dictionary(try members.mapValues { try SpaceValue(json: $0) })
        case "floatTensor":
            let (values, shape) = try Self.tensor(body, tag: tag) { $0.doubleValue.map { Float($0) } }
            self = .floatTensor(try TensorValue(values, shape: shape))
        case "intTensor":
            let (values, shape) = try Self.tensor(body, tag: tag) { $0.intValue }
            self = .intTensor(try TensorValue(values, shape: shape))
        case "boolTensor":
            let (values, shape) = try Self.tensor(body, tag: tag) { $0.boolValue }
            self = .boolTensor(try TensorValue(values, shape: shape))
        case "sequence":
            self = .sequence(try Self.list(body, tag: tag) { try SpaceValue(json: $0) })
        case "graph":
            guard let nodes = body["nodes"], let edges = body["edges"] else {
                throw Self.malformed("graph")
            }
            self = .graph(
                GraphSpaceValue(
                    nodes: try Self.list(nodes, tag: tag) { try SpaceValue(json: $0) },
                    edges: try Self.list(edges, tag: tag) { edge in
                        guard let source = edge["source"]?.intValue,
                            let target = edge["target"]?.intValue,
                            let value = edge["value"]
                        else { return nil }
                        return GraphSpaceEdgeValue(source: source, target: target, value: try SpaceValue(json: value))
                    }
                )
            )
        default:
            throw GymnazoError.invalidConfiguration("Unknown SpaceValue case \(tag) in JSON.")
        }
    }

    private static func floatJSON(_ value: Float) throws -> JSONValue {
        // Going through the Float's shortest description keeps 0.1 as 0.1 instead of
        // 0.10000000149011612, and still decodes to the same Float.
        try .number(Double("\(value)") ?? Double(value))
    }

    private static func tensorJSON(_ values: [JSONValue], shape: [Int]) -> JSONValue {
        ["values": .array(values), "shape": .array(shape.map(JSONValue.int))]
    }

    private static func tensor<T>(
        _ body: JSONValue,
        tag: String,
        _ read: (JSONValue) -> T?
    ) throws -> ([T], [Int]) {
        guard let values = body["values"], let shape = body["shape"] else { throw malformed(tag) }
        return (try list(values, tag: tag, read), try list(shape, tag: tag) { $0.intValue })
    }

    private static func list<T>(
        _ body: JSONValue,
        tag: String,
        _ read: (JSONValue) throws -> T?
    ) throws -> [T] {
        guard let elements = body.arrayValue else { throw malformed(tag) }
        return try elements.map { element in
            guard let value = try read(element) else { throw malformed(tag) }
            return value
        }
    }

    private static func malformed(_ expected: String) -> GymnazoError {
        .invalidConfiguration("SpaceValue JSON is malformed: expected \(expected).")
    }
}

extension SpaceValue: Codable {
    public init(from decoder: Decoder) throws {
        try self.init(json: JSONValue(from: decoder))
    }

    public func encode(to encoder: Encoder) throws {
        try jsonValue().encode(to: encoder)
    }
}

extension SpaceValueConvertible {
    /// Encodes a value of this space as JSON, like Gymnasium's `Space.to_jsonable`.
    ///
    /// - Parameter value: A value in the space.
    /// - Returns: The tagged JSON form of the value's ``SpaceValue``.
    /// - Throws: If the value holds NaN or infinity.
    public func toJSONable(_ value: Value) throws -> JSONValue {
        try encodeValue(value).jsonValue()
    }

    /// Decodes a value of this space from JSON, like Gymnasium's `Space.from_jsonable`.
    ///
    /// - Parameter json: JSON written by ``toJSONable(_:)``.
    /// - Returns: The decoded value.
    /// - Throws: If the JSON is malformed or the value is outside the space.
    public func fromJSONable(_ json: JSONValue) throws -> Value {
        guard let value = decodeValue(try SpaceValue(json: json)), containsValue(value) else {
            throw GymnazoError.invalidConfiguration("JSON value is not in \(Self.self).")
        }
        return value
    }

    /// Encodes several values, in order.
    public func toJSONable(values: [Value]) throws -> [JSONValue] {
        try values.map { try toJSONable($0) }
    }

    /// Decodes several values, in order.
    public func fromJSONable(values: [JSONValue]) throws -> [Value] {
        try values.map { try fromJSONable($0) }
    }
}

extension AnyValueSpace {
    /// Encodes a value of this space as JSON, like Gymnasium's `Space.to_jsonable`.
    ///
    /// - Throws: If the value is outside the space or holds NaN or infinity.
    public func toJSONable(_ value: SpaceValue) throws -> JSONValue {
        guard containsValue(value) else {
            throw GymnazoError.invalidConfiguration("Value is not in the space.")
        }
        return try value.jsonValue()
    }

    /// Decodes a value of this space from JSON, like Gymnasium's `Space.from_jsonable`.
    ///
    /// - Throws: If the JSON is malformed or the value is outside the space.
    public func fromJSONable(_ json: JSONValue) throws -> SpaceValue {
        let value = try SpaceValue(json: json)
        guard containsValue(value) else {
            throw GymnazoError.invalidConfiguration("JSON value is not in the space.")
        }
        return value
    }
}
