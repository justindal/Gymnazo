import MLX

enum LunarLanderObservation {
    static let low: [Float] = [-2.5, -2.5, -10, -10, -2 * .pi, -10, 0, 0]
    static let high: [Float] = [2.5, 2.5, 10, 10, 2 * .pi, 10, 1, 1]

    static var space: Box {
        Box(low: MLXArray(low), high: MLXArray(high), dtype: .float32)
    }

    /// Moves readings beyond the space's bounds to the nearest bound. A lander that climbs off the
    /// top of the screen keeps flying, so its height has no limit of its own.
    static func bounded(_ values: [Float]) throws -> TensorValue<Float> {
        let bounded = zip(values, zip(low, high)).map { value, bounds in
            min(max(value, bounds.0), bounds.1)
        }
        return try TensorValue(bounded, shape: [low.count])
    }
}
