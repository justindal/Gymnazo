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
    /// Writes the state of every optimizer that has taken a step.
    static func save(_ slots: [OptimizerSlot], to directory: URL) throws {
        let url = directory.appendingPathComponent(CheckpointFiles.optimizer)
        var arrays: [String: MLXArray] = [:]
        for slot in slots {
            for (key, value) in slot.optimizer.state().flattened(prefix: slot.name) {
                arrays[key] = value
            }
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
            var state: [String: MLXArray] = [:]
            for (path, parameter) in slot.module.trainableParameters().flattened() {
                let fresh = slot.optimizer.newState(parameter: parameter)
                for (field, expected) in slot.optimizer.exportState(fresh) {
                    let key = "\(slot.name).\(path).\(field)"
                    guard let loaded = saved[key], loaded.shape == expected.shape else {
                        throw PersistenceError.invalidCheckpoint(
                            "Optimizer state does not match the network at \(key)")
                    }
                    state["\(path).\(field)"] = loaded.asType(expected.dtype)
                }
            }
            slot.optimizer.update(parameters: ModuleParameters.unflattened(state))
            eval(slot.optimizer)
        }
    }
}
