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
}
