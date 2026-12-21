//
//  OptimizerCheckpoint.swift
//  Gymnazo
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// An optimizer, the module it trains, and the name that prefixes its arrays in a checkpoint.
struct OptimizerSlot {
    let name: String
    let optimizer: Adam
    let module: Module

    init(_ name: String, _ optimizer: Adam, _ module: Module) {
        self.name = name
        self.optimizer = optimizer
        self.module = module
    }
}

/// Saves and restores Adam moments and step counts.
enum OptimizerCheckpoint {
    private static let fields = ["m", "v", "step"]

    /// Writes the state of every optimizer that has taken a step.
    static func save(_ slots: [OptimizerSlot], to directory: URL) throws {
        let url = directory.appendingPathComponent(CheckpointFiles.optimizer)
        var arrays: [String: MLXArray] = [:]
        for slot in slots {
            for (key, value) in state(of: slot) { arrays[key] = value }
        }
        guard !arrays.isEmpty else {
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }
            return
        }
        eval(arrays.values)
        try MLX.save(arrays: arrays, url: url)
    }

    /// Restores the optimizers found in the checkpoint and leaves the others fresh.
    static func restore(_ slots: [OptimizerSlot], from directory: URL) throws {
        let url = directory.appendingPathComponent(CheckpointFiles.optimizer)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let saved = try MLX.loadArrays(url: url)
        for slot in slots where saved.keys.contains(where: { $0.hasPrefix("\(slot.name).") }) {
            createState(for: slot)
            for (key, value) in state(of: slot) {
                guard let loaded = saved[key], loaded.shape == value.shape else {
                    throw PersistenceError.invalidCheckpoint(
                        "Optimizer state does not match the network at \(key)")
                }
                value._updateInternal(loaded.asType(value.dtype))
            }
            eval(slot.module, slot.optimizer)
        }
    }

    /// Names the optimizer's arrays after the parameters they belong to.
    ///
    /// The optimizer lists its state in the same sorted key order as the module's parameters. It
    /// has none before its first update.
    private static func state(of slot: OptimizerSlot) -> [(String, MLXArray)] {
        let keys = slot.module.trainableParameters().flattened().flatMap { key, _ in
            fields.map { "\(slot.name).\(key).\($0)" }
        }
        let state = slot.optimizer.innerState()
        guard state.count >= keys.count else { return [] }
        return Array(zip(keys, state.suffix(keys.count)))
    }

    /// Makes the optimizer allocate its state, which it only does during an update.
    private static func createState(for slot: OptimizerSlot) {
        let parameters = slot.module.trainableParameters().mapValues { $0 + 0 }
        eval(parameters)
        slot.optimizer.update(
            model: slot.module, gradients: parameters.mapValues { MLXArray.zeros(like: $0) })
        slot.module.update(parameters: parameters)
    }
}
