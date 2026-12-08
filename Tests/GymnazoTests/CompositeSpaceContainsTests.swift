import MLX
import Testing

@testable import Gymnazo

@Suite("Dict and Tuple membership for mixed sub-spaces")
struct CompositeSpaceContainsTests {
    @Test
    func dictContainsItsOwnSampleWithDiscreteAndBox() {
        let space = Dict([
            "action": Discrete(n: 4),
            "position": Box(low: -1, high: 1, shape: [2]),
        ])
        for seed in 0..<20 {
            let sample = space.sample(key: MLX.key(UInt64(seed)))
            #expect(space.contains(sample))
        }
    }

    @Test
    func tupleContainsItsOwnSampleWithMixedSubspaces() {
        let space = Tuple(
            Discrete(n: 3, start: 2),
            Box(low: 0, high: 5, shape: [2, 2]),
            MultiDiscrete([2, 3]),
            MultiBinary(n: 3)
        )
        for seed in 0..<20 {
            let sample = space.sample(key: MLX.key(UInt64(seed)))
            #expect(space.contains(sample))
        }
    }

    @Test
    func nestedCompositeContainsItsOwnSample() {
        let space = Dict([
            "inner": Tuple(Discrete(n: 2), Box(low: 0, high: 1, shape: [1])),
            "flag": MultiBinary(n: 2),
        ])
        for seed in 0..<10 {
            #expect(space.contains(space.sample(key: MLX.key(UInt64(seed)))))
        }
    }

    @Test
    func rejectsNonIntegralValueForIntegerSubspace() {
        let space = Tuple(Discrete(n: 4), Box(low: -1, high: 1, shape: [1]))
        #expect(space.contains(MLXArray([2, 0.5] as [Float])))
        #expect(!space.contains(MLXArray([1.5, 0.5] as [Float])))
        #expect(!space.contains(MLXArray([4, 0.5] as [Float])))
        #expect(!space.contains(MLXArray([2, 0.5, 0] as [Float])))
    }

    @Test
    func typedDictionaryContainsItsOwnSample() throws {
        let space = DictionaryValueSpace([
            "action": AnyValueSpace(try DiscreteValueSpace(n: 4)),
            "position": AnyValueSpace(try BoxValueSpace(low: -1, high: 1, shape: [2])),
        ])
        var generator = SeededGenerator(seed: 3)
        for _ in 0..<10 {
            #expect(space.containsValue(try space.sample(using: &generator)))
        }
    }
}
