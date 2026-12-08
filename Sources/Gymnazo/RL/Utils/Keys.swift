import MLX

/// Splits `key`, stores one half back into it, and returns the other half for sampling.
public func nextKey(for key: inout MLXArray, stream: StreamOrDevice = .default) -> MLXArray {
    let (newKey, useKey) = MLX.split(key: key, stream: stream)
    key = newKey
    return useKey
}

/// The seed for the first environment reset of a `learn` call.
///
/// A run that starts from zero uses the training seed. A resumed run gets a different seed, so it
/// does not replay the start of training, but the same one each time, so it stays reproducible.
func environmentSeed(_ seed: UInt64?, timesteps: Int) -> UInt64? {
    seed.map { $0 &+ UInt64(timesteps) }
}
