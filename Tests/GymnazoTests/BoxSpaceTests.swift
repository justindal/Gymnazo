import MLX
import Testing

@testable import Gymnazo

@Suite("Box space sampling and membership")
struct BoxSpaceTests {
    @Test
    func testScalarBoundsSampleContains() async throws {
        let box = Box(low: -1.0, high: 1.0, shape: [3], dtype: .float32)
        var key = MLX.key(777)
        for _ in 0..<10 {
            let (k, _) = MLX.split(key: key)
            key = k
            let x = box.sample(key: key)
            #expect(box.contains(x))
        }
    }

    @Test
    func testArrayBoundsContains() async throws {
        let low = MLXArray([-1.0 as Float, 0.0 as Float, -2.0 as Float])
        let high = MLXArray([1.0 as Float, 2.0 as Float, 2.0 as Float])
        let box = Box(low: low, high: high, dtype: .float32)
        let inside = MLXArray([0.0 as Float, 1.0 as Float, -1.0 as Float])
        let outside = MLXArray([2.0 as Float, 1.0 as Float, -1.0 as Float])
        #expect(box.contains(inside))
        #expect(box.contains(outside) == false)
    }

    @Test(arguments: [DType.uint8, .int8, .int32, .int64])
    func integerSamplesCoverBothBoundsEvenly(dtype: DType) {
        let low = dtype == .uint8 ? 0 : -3
        let box = Box(low: Float(low), high: 3, shape: [1], dtype: dtype)
        let count = 1_000 * (3 - low + 1)
        let samples = box.sampleBatch(key: MLX.key(5), count: count)
        #expect(samples.dtype == dtype)

        let frequencies = Dictionary(
            grouping: samples.asType(.int32).asArray(Int32.self), by: { Int($0) }
        ).mapValues(\.count)
        #expect(frequencies.keys.sorted() == Array(low...3))
        #expect(frequencies.values.allSatisfy { (800...1_200).contains($0) })
    }

    @Test
    func binaryIntegerBoxSamplesBothValues() {
        let box = Box(low: 0, high: 1, shape: [64], dtype: .int32)
        #expect(Set(box.sample(key: MLX.key(3)).asArray(Int32.self)) == [0, 1])
    }

    @Test
    func fullWidthIntegerBoxesReachTheirLimits() {
        let bytes = Box(low: 0, high: 255, shape: [20_000], dtype: .uint8)
            .sample(key: MLX.key(7)).asArray(UInt8.self)
        #expect(bytes.min() == 0)
        #expect(bytes.max() == 255)

        let signed = Box(low: -128, high: 127, shape: [20_000], dtype: .int8)
            .sample(key: MLX.key(7)).asArray(Int8.self)
        #expect(signed.min() == -128)
        #expect(signed.max() == 127)
    }

    @Test
    func integerSamplesStayExactFarFromZero() {
        let box = Box(
            low: MLXArray([Int32(1_000_000_000)]),
            high: MLXArray([Int32(1_000_000_003)]),
            dtype: .int32
        )
        let samples = box.sampleBatch(key: MLX.key(11), count: 200).asArray(Int32.self)
        #expect(Set(samples) == Set(1_000_000_000...1_000_000_003))
    }
}
