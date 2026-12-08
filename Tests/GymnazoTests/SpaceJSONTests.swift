import MLX
import Testing

@testable import Gymnazo

@Suite("Space JSON")
struct SpaceJSONTests {
    @Test
    func discreteSamplesAreNumbers() throws {
        let space = Discrete(n: 5, start: 2)
        let sample = space.sample(key: MLX.key(1))
        let json = try space.toJSONable(sample)
        #expect(json.intValue == Int(sample.asArray(Int32.self)[0]))

        let decoded = try space.fromJSONable(json)
        #expect(decoded.asArray(Int32.self) == sample.asArray(Int32.self))
        #expect(throws: GymnazoError.self) { _ = try space.fromJSONable(.int(9)) }
    }

    @Test
    func boxSamplesAreNestedArrays() throws {
        let space = Box(low: -1, high: 1, shape: [2, 3])
        let sample = space.sample(key: MLX.key(2))
        let json = try space.toJSONable(sample)

        let rows = try #require(json.arrayValue)
        #expect(rows.count == 2)
        #expect(rows.allSatisfy { $0.arrayValue?.count == 3 })

        let decoded = try space.fromJSONable(JSONValue(jsonString: json.jsonString()))
        #expect(decoded.shape == [2, 3])
        #expect(decoded.dtype == .float32)
        #expect(decoded.asArray(Float.self) == sample.asArray(Float.self))
    }

    @Test
    func boxRejectsWrongShapeAndOutOfBounds() throws {
        let space = Box(low: 0, high: 1, shape: [2])
        #expect(throws: GymnazoError.self) { _ = try space.fromJSONable([0.5]) }
        #expect(throws: GymnazoError.self) { _ = try space.fromJSONable([0.5, 3.0]) }
        #expect(throws: GymnazoError.self) { _ = try space.fromJSONable([[0.5], [0.5, 0.5]]) }
    }

    @Test
    func multiDiscreteAndMultiBinaryRoundTrip() throws {
        let multiDiscrete = MultiDiscrete([3, 4, 5])
        let md = multiDiscrete.sample(key: MLX.key(3))
        let mdDecoded = try multiDiscrete.fromJSONable(multiDiscrete.toJSONable(md))
        #expect(mdDecoded.asArray(Int32.self) == md.asArray(Int32.self))

        let multiBinary = MultiBinary(shape: [2, 2])
        let mb = multiBinary.sample(key: MLX.key(4))
        let mbJSON = try multiBinary.toJSONable(mb)
        #expect(mbJSON.arrayValue?.count == 2)
        let mbDecoded = try multiBinary.fromJSONable(mbJSON)
        #expect(mbDecoded.asArray(Int32.self) == mb.asArray(Int32.self))
    }

    @Test
    func textSamplesAreStrings() throws {
        let space = TextSpace(minLength: 1, maxLength: 6, charset: ["a", "b", "c"])
        let sample = space.sample(key: MLX.key(5))
        let json = try space.toJSONable(sample)
        let string = try #require(json.stringValue)
        #expect(space.containsString(string))

        let decoded = try space.fromJSONable(json)
        #expect(decoded.asArray(Int32.self) == sample.asArray(Int32.self))
        #expect(throws: GymnazoError.self) { _ = try space.fromJSONable("xyz") }
    }

    @Test
    func tupleAndDictUseArraysAndObjects() throws {
        let tuple = Tuple(Discrete(n: 3), Box(low: 0, high: 1, shape: [2]))
        let tupleSample = tuple.sample(key: MLX.key(6))
        let tupleJSON = try tuple.toJSONable(tupleSample)
        #expect(tupleJSON.arrayValue?.count == 2)
        #expect(tupleJSON.arrayValue?.first?.intValue != nil)
        let tupleDecoded = try tuple.fromJSONable(tupleJSON)
        #expect(tupleDecoded.asArray(Float.self) == tupleSample.asArray(Float.self))

        let dict = Dict(["position": Box(low: -1, high: 1, shape: [2]), "lives": Discrete(n: 4)])
        let dictSample = dict.sample(key: MLX.key(7))
        let dictJSON = try dict.toJSONable(dictSample)
        #expect(Set(dictJSON.objectValue.map { Array($0.keys) } ?? []) == ["position", "lives"])
        #expect(dictJSON["lives"]?.intValue != nil)
        let dictDecoded = try dict.fromJSONable(dictJSON)
        #expect(dictDecoded.asArray(Float.self) == dictSample.asArray(Float.self))
        #expect(dict.contains(dictDecoded))
    }

    @Test
    func batchHelpersKeepOrder() throws {
        let space = Discrete(n: 10)
        let samples = (0..<4).map { space.sample(key: MLX.key(UInt64($0))) }
        let json = try space.toJSONable(samples: samples)
        let decoded = try space.fromJSONable(samples: json)
        #expect(decoded.map { $0.asArray(Int32.self) } == samples.map { $0.asArray(Int32.self) })
    }

    @Test
    func anySpaceDelegatesToBase() throws {
        let space = AnySpace(Discrete(n: 2))
        #expect(try space.toJSONable(MLXArray([Int32(1)])).intValue == 1)
    }

    @Test
    func sequenceSpacesAreUnsupported() throws {
        let space = SequenceSpace(space: MultiBinary(n: 2), maxLength: 3)
        let sample = space.sample(key: MLX.key(8))
        #expect(throws: GymnazoError.self) { _ = try space.toJSONable(sample) }
    }

    @Test
    func spaceValuesRoundTripLosslessly() throws {
        let graph = GraphSpaceValue(
            nodes: [.floatTensor(try TensorValue([0.1, 2], shape: [2]))],
            edges: [GraphSpaceEdgeValue(source: 0, target: 0, value: .discrete(1))]
        )
        let values: [SpaceValue] = [
            .bool(true),
            .double(0.25),
            .continuous([0.1, -3.5], shape: [2]),
            .discrete(-2),
            .multiDiscrete([1, 2]),
            .multiBinary([true, false]),
            .text("hello"),
            .tuple([.discrete(1), .text("a")]),
            .dictionary(["a": .discrete(0), "b": .multiBinary([true])]),
            .intTensor(try TensorValue([1, 2, 3, 4], shape: [2, 2])),
            .boolTensor(try TensorValue([true], shape: [1])),
            .sequence([.discrete(3), .discrete(4)]),
            .graph(graph),
        ]
        for value in values {
            let text = try value.jsonValue().jsonString()
            #expect(try SpaceValue(json: JSONValue(jsonString: text)) == value)
        }
        #expect(try SpaceValue(json: ["continuous": ["values": [0.1], "shape": [1]]]) == .continuous([0.1], shape: [1]))
        #expect(throws: GymnazoError.self) { _ = try SpaceValue(json: ["nope": 1]) }
        #expect(throws: GymnazoError.self) { _ = try SpaceValue.double(.nan).jsonValue() }
    }

    @Test
    func typedSpacesValidateDecodedValues() throws {
        let box = try BoxValueSpace(low: -1, high: 1, shape: [2])
        var generator = SeededGenerator(seed: 11)
        let sample = try box.sample(using: &generator)
        let json = try box.toJSONable(sample)
        #expect(try box.fromJSONable(json) == sample)

        let outside = try TensorValue<Float>([5, 0], shape: [2])
        #expect(throws: GymnazoError.self) {
            _ = try box.fromJSONable(SpaceValue.floatTensor(outside).jsonValue())
        }

        let erased = AnyValueSpace(try DiscreteValueSpace(n: 3))
        #expect(try erased.fromJSONable(["discrete": 2]) == .discrete(2))
        #expect(throws: GymnazoError.self) { _ = try erased.fromJSONable(["discrete": 7]) }
    }
}
