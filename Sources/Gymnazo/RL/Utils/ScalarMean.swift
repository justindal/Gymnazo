import MLX

/// Returns the mean of evaluated scalars, or `nil` when there are none.
///
/// Reading the values and averaging them here avoids the GPU work and the wait that averaging the
/// arrays would cost after every training round.
func scalarMean(_ values: [MLXArray]) -> Double? {
    guard !values.isEmpty else { return nil }
    let total = values.reduce(0.0) { $0 + Double($1.scalarValue(Float.self)) }
    return total / Double(values.count)
}
