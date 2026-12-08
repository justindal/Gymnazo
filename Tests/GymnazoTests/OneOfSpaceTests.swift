import MLX
import Testing

@testable import Gymnazo

@Suite("OneOf space")
struct OneOfSpaceTests {
    private let space = OneOf(Discrete(n: 3), Box(low: -1, high: 1, shape: [2, 2]))

    @Test
    func packedSamplesBelongToTheSpace() {
        #expect(space.packedSize == 5)
        for seed in 0..<20 {
            let sample = space.sample(key: MLX.key(UInt64(seed)))
            #expect(sample.shape == [5])
            #expect(space.contains(sample))
        }
    }

    @Test
    func sampleOneOfReturnsIndexAndValue() {
        for seed in 0..<20 {
            let (index, value) = space.sampleOneOf(key: MLX.key(UInt64(seed)))
            #expect(space.containsOneOf(index: index, value: value))
        }
    }

    @Test
    func maskRestrictsTheChosenSubspace() {
        for seed in 0..<10 {
            let (index, _) = space.sampleOneOf(
                key: MLX.key(UInt64(seed)), mask: MLXArray([0, 1] as [Int32]))
            #expect(index == 1)
        }
    }

    @Test
    func rejectsBadIndexValueAndPadding() {
        #expect(space.contains(MLXArray([0, 2, 0, 0, 0] as [Float])))
        #expect(!space.contains(MLXArray([2, 0, 0, 0, 0] as [Float])))
        #expect(!space.contains(MLXArray([0, 3, 0, 0, 0] as [Float])))
        #expect(!space.contains(MLXArray([0, 2, 0, 1, 0] as [Float])))
        #expect(!space.contains(MLXArray([1, 2, 0, 0] as [Float])))
        #expect(!space.contains(MLXArray([1, 0.5, 0, 0, 2] as [Float])))
    }

    @Test
    func nestsInsideTuple() {
        let nested = Tuple(space, Discrete(n: 2))
        for seed in 0..<10 {
            #expect(nested.contains(nested.sample(key: MLX.key(UInt64(seed)))))
        }
    }

    @Test
    func flattensWithGymnasiumLayout() throws {
        let flatSpace = try #require(try flattenSpaceToBox(space))
        #expect(flatSpace.shape == [5])
        #expect(flatSpace.low.asArray(Float.self) == [0, -1, -1, -1, -1])
        #expect(flatSpace.high.asArray(Float.self) == [1, 1, 1, 1, 1])

        let sample = OneOfSample(index: 0, value: MLXArray(Int32(2)))
        let flat = try #require(try flatten(space: space, sample: sample) as? MLXArray)
        #expect(flat.asArray(Float.self) == [0, 0, 0, 1, 0])
        let restored = try #require(try unflatten(space: space, flattened: flat) as? OneOfSample)
        #expect(restored.index == 0)
        #expect((restored.value as? MLXArray)?.item(Int32.self) == 2)
    }

    @Test
    func typedSpaceRoundTrips() throws {
        let typed = try OneOfValueSpace([
            AnyValueSpace(try DiscreteValueSpace(n: 3)),
            AnyValueSpace(try BoxValueSpace(low: -1, high: 1, shape: [2])),
        ])
        #expect(typed.flatDimension == 4)
        var generator = SeededGenerator(seed: 7)
        for _ in 0..<20 {
            let value = try typed.sample(using: &generator)
            #expect(typed.containsValue(value))
            #expect(typed.decodeValue(typed.encodeValue(value)) == value)
            #expect(try typed.unflattenValue(try typed.flattenValue(value)) == value)
        }
        #expect(!typed.containsValue(OneOfValue(index: 2, value: .discrete(0))))
        #expect(!typed.containsValue(OneOfValue(index: 0, value: .discrete(5))))

        let erased = AnyValueSpace(typed)
        #expect(erased.containsValue(.tuple([.discrete(1), .continuous([0, 0.5], shape: [2])])))
    }
}
