import MLX
import Testing

@testable import Gymnazo

@Suite("Discrete space sampling and membership")
struct DiscreteSpaceTests {
    @Test
    func testContains() async throws {
        let space = Discrete(n: 5, start: 0)
        #expect(space.contains(MLXArray(Int32(0))))
        #expect(space.contains(MLXArray(Int32(4))))
        #expect(space.contains(MLXArray(Int32(-1))) == false)
        #expect(space.contains(MLXArray(Int32(5))) == false)

        let shifted = Discrete(n: 3, start: 2)
        #expect(shifted.contains(MLXArray(Int32(1))) == false)
        #expect(shifted.contains(MLXArray(Int32(2))))
        #expect(shifted.contains(MLXArray(Int32(4))))
        #expect(shifted.contains(MLXArray(Int32(5))) == false)
    }

    @Test
    func testSampleWithMask() async throws {
        var key = MLX.key(123)
        let space = Discrete(n: 6)
        let maskValues: [Float] = (0..<6).map { $0 == 3 ? Float(1) : Float(0) }
        let mask = MLXArray(maskValues)
        for _ in 0..<20 {
            let (k, _) = MLX.split(key: key)
            key = k
            let v = space.sample(key: key, mask: mask)
            #expect(v.item(Int.self) == 3)
        }
    }

    @Test
    func testSampleWithProbability() async throws {
        var key = MLX.key(456)
        let space = Discrete(n: 4)
        let prob = MLXArray([Float](arrayLiteral: 0.0, 0.0, 1.0, 0.0))
        for _ in 0..<20 {
            let (k, _) = MLX.split(key: key)
            key = k
            let v = space.sample(key: key, probability: prob)
            #expect(v.item(Int.self) == 2)
        }
    }

    @Test
    func containsReadsEveryIntegerType() {
        let space = Discrete(n: 3, start: -1)
        #expect(space.contains(MLXArray([Int8(-1)])))
        #expect(space.contains(MLXArray([UInt8(1)])))
        #expect(space.contains(MLXArray([UInt32(1)])))
        #expect(space.contains(MLXArray([Int64(-1)])))
        #expect(space.contains(MLXArray([UInt64(1)])))

        #expect(!space.contains(MLXArray([UInt8.max])))
        #expect(!space.contains(MLXArray([Int64.max])))
        #expect(!space.contains(MLXArray([UInt64.max])))
        #expect(!space.contains(MLXArray([Float(1)])))
        #expect(!space.contains(MLXArray([Int32(0), 1])))
    }
}
