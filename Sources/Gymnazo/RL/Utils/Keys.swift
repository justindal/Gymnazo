import MLX

/// Splits `key`, stores one half back into it, and returns the other half for sampling.
public func nextKey(for key: inout MLXArray, stream: StreamOrDevice = .default) -> MLXArray {
    let (newKey, useKey) = MLX.split(key: key, stream: stream)
    key = newKey
    return useKey
}
