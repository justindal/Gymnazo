import Foundation
import MLX
import MLXNN

/// Errors from saving or loading checkpoints.
public enum PersistenceError: Error, LocalizedError {
    case missingFile(String)
    case invalidCheckpoint(String)
    case incompatibleVersion(String)

    /// A description of the error.
    public var errorDescription: String? {
        switch self {
        case .missingFile(let name):
            return "Missing required file: \(name)"
        case .invalidCheckpoint(let reason):
            return "Invalid checkpoint: \(reason)"
        case .incompatibleVersion(let version):
            return "Incompatible checkpoint version: \(version)"
        }
    }
}

enum CheckpointFiles {
    static let policy = "policy.safetensors"
    static let target = "target.safetensors"
    static let critic = "critic.safetensors"
    static let criticTarget = "critic_target.safetensors"
    static let entropy = "entropy.safetensors"
    static let optimizer = "optimizer.safetensors"
    static let normalization = "normalization.json"
    static let qTable = "q_table.safetensors"
    static let bufferDirectory = "replay_buffer"
}

extension Module {
    func saveWeights(to url: URL) throws {
        let flattened = self.parameters().flattened()
        let weights = Dictionary(uniqueKeysWithValues: flattened)
        eval(weights.values)
        try MLX.save(arrays: weights, url: url)
    }

    func loadWeights(from url: URL) throws {
        let loaded = try MLX.loadArrays(url: url)
        try requireCustomExtractorWeights(in: loaded, file: url.lastPathComponent)
        do {
            try self.update(
                parameters: ModuleParameters.unflattened(loaded),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
        } catch {
            throw PersistenceError.invalidCheckpoint(
                "\(url.lastPathComponent) does not fit the network for this environment: \(error)")
        }
        eval(self.parameters())
    }

    /// Throws unless `weights` has every weight of the custom features extractors.
    ///
    /// Without this, layers that were added after the agent was saved would keep random weights.
    private func requireCustomExtractorWeights(
        in weights: [String: MLXArray], file: String
    ) throws {
        for (path, module) in namedModules() where isCustomFeaturesExtractor(module) {
            for (key, _) in module.parameters().flattened(prefix: path) where weights[key] == nil {
                throw PersistenceError.invalidCheckpoint(
                    "\(file) has no weights for \(key). The features extractor has changed since "
                        + "the agent was saved.")
            }
        }
    }
}
