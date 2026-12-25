import MLX

extension MLXArray {
    /// Returns a scalar value and asserts the array is truly scalar (shape []).
    func scalarValue<T: HasDType>(_ type: T.Type = T.self) -> T {
        precondition(
            ndim == 0,
            "MLXArray.scalarValue requires a scalar array, got shape \(shape)"
        )
        return item(type)
    }

    /// Returns the only element in the array.
    ///
    /// Accepts any shape that holds one element, and rejects anything larger.
    func singletonValue<T: HasDType>(_ type: T.Type = T.self) -> T {
        precondition(
            size == 1,
            "MLXArray.singletonValue requires exactly one element, got shape \(shape)"
        )
        return item(type)
    }

    /// Returns the array as `float32` when it is `float64`, and unchanged otherwise.
    ///
    /// Swift reads `[2.0]` as `[Double]`, and MLX stops the process when it computes with
    /// `float64` on the GPU. The conversion runs on the CPU for the same reason.
    var withoutFloat64: MLXArray {
        dtype == .float64 ? asType(.float32, stream: .cpu) : self
    }
}
