import MLX
import Testing

@testable import Gymnazo

@Suite("Sampling spaces with a generator")
struct GeneratorSamplingTests {
    private func samples(from space: any Space, seed: UInt64, count: Int = 20) -> [[Float]] {
        var generator = SeededGenerator(seed: seed)
        return (0..<count).map { _ in
            let sample = space.sample(using: &generator)
            #expect(space.contains(sample))
            return sample.asType(.float32).asArray(Float.self)
        }
    }

    @Test
    func advancesTheGeneratorAndRepeatsForTheSameSeed() {
        let spaces: [any Space] = [
            Discrete(n: 6), Box(low: -1, high: 1, shape: [3]), MultiDiscrete([3, 5]),
            MultiBinary(n: 8), AnySpace(Discrete(n: 6, start: 2)),
        ]
        for space in spaces {
            let first = samples(from: space, seed: 1)
            #expect(Set(first).count > 1)
            #expect(samples(from: space, seed: 1) == first)
            #expect(samples(from: space, seed: 2) != first)
        }
    }

    @Test
    func usesMasksAndProbabilities() {
        let space = Discrete(n: 4)
        var generator = SeededGenerator(seed: 3)
        for _ in 0..<20 {
            let masked = space.sample(using: &generator, mask: MLXArray([Int8(0), 0, 1, 0]))
            #expect(masked.item(Int.self) == 2)
            let weighted = space.sample(
                using: &generator, probability: MLXArray([Float(0), 1, 0, 0]))
            #expect(weighted.item(Int.self) == 1)
        }
    }

    @Test
    func acceptsTheSystemGenerator() {
        var generator = SystemRandomNumberGenerator()
        let space = Discrete(n: 3)
        #expect(space.contains(space.sample(using: &generator)))
    }
}
