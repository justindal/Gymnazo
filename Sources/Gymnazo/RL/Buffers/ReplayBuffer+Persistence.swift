import Foundation
import MLX

struct ReplayBufferMetadata: Codable {
    let bufferSize: Int
    let requestedBufferSize: Int?
    let optimizeMemoryUsage: Bool
    let handleTimeoutTermination: Bool
    let frameStack: ReplayBuffer.Configuration.FrameStackConfig?
    let seed: UInt64?
    let position: Int
    let isFull: Bool
    let count: Int
    let numEnvs: Int
    /// `nil` in files from v0.18 and earlier, which have no masks.
    let hasNextActionMasks: Bool?
    /// `nil` in files from v0.18 and earlier, which don't say where a run started.
    let runs: [ReplayRuns.Run]?
    /// `nil` without prioritized replay.
    let prioritizedReplay: PrioritizedReplay?
    let highestPriority: Float?
}

extension ReplayBuffer: BufferPersisting {
    public func save(to url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)

        let n = count
        guard n > 0 else { return }

        let observationCount =
            config.optimizeMemoryUsage && n < bufferSize ? n + 1 : n
        // One field at a time, so that only one of them is in memory twice.
        func save(_ values: @autoclosure () -> MLXArray, _ name: String) throws {
            try MLX.save(
                arrays: ["data": values()],
                url: url.appendingPathComponent("\(name).safetensors"))
        }
        try save(observationColumn.prefix(observationCount), "observations")
        try save(actionColumn.prefix(n), "actions")
        try save(rewards[0..<n], "rewards")
        try save(dones[0..<n], "dones")
        try save(timeouts[0..<n], "timeouts")
        if let nextObservationColumn {
            try save(nextObservationColumn.prefix(n), "next_observations")
        }
        if let nextActionMasks {
            try save(nextActionMasks.prefix(n), "next_action_masks")
        }

        if let priorities {
            try save(MLXArray(priorities.prefix(n)), "priorities")
        }

        let meta = ReplayBufferMetadata(
            bufferSize: config.bufferSize,
            requestedBufferSize: allocationInfo.requested,
            optimizeMemoryUsage: config.optimizeMemoryUsage,
            handleTimeoutTermination: config.handleTimeoutTermination,
            frameStack: config.frameStack,
            seed: config.seed,
            position: position,
            isFull: isBufferFull,
            count: n,
            numEnvs: numEnvs,
            hasNextActionMasks: nextActionMasks != nil,
            runs: runs.saved(count: n),
            prioritizedReplay: priorities?.settings,
            highestPriority: priorities?.highest
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let metaData = try encoder.encode(meta)
        try metaData.write(to: url.appendingPathComponent("buffer_meta.json"))
    }

    public mutating func load(from url: URL) throws {
        let metaURL = url.appendingPathComponent("buffer_meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw PersistenceError.missingFile("buffer_meta.json")
        }

        let metaData = try Data(contentsOf: metaURL)
        let meta = try JSONDecoder().decode(ReplayBufferMetadata.self, from: metaData)

        try validateMetadata(meta)

        guard meta.count > 0 else {
            reset()
            return
        }

        let loadedObservations = try loadColumn(
            "observations", from: url, rowShape: storageObsShape, dtype: storageObsDtype)
        let loadedActions = try loadColumn(
            "actions", from: url, rowShape: [actionDim], dtype: .float32)
        let loadedRewards = try loadValues("rewards", from: url)
        let loadedDones = try loadValues("dones", from: url)
        let loadedTimeouts = try loadValues("timeouts", from: url)
        let loadedActionMasks =
            meta.hasNextActionMasks == true ? try loadNextActionMasks(from: url) : nil
        let loadedPriorities = try loadPriorities(meta, from: url)

        if !config.optimizeMemoryUsage {
            let nextURL = url.appendingPathComponent("next_observations.safetensors")
            if FileManager.default.fileExists(atPath: nextURL.path) {
                nextObservationColumn = try loadColumn(
                    "next_observations", from: url, rowShape: storageObsShape,
                    dtype: storageObsDtype)
            }
        }

        observationColumn = loadedObservations
        actionColumn = loadedActions
        rewardValues = loadedRewards
        doneValues = loadedDones.map { $0 > 0.5 }
        timeoutValues = loadedTimeouts.map { $0 > 0.5 }
        nextActionMasks = loadedActionMasks
        priorities = loadedPriorities

        position = meta.position
        isBufferFull = meta.isFull
        runs = ReplayRuns(
            runs: meta.runs ?? [.init(start: 0, numEnvs: meta.numEnvs)], count: meta.count)
    }

    private func validateMetadata(_ meta: ReplayBufferMetadata) throws {
        guard meta.bufferSize == config.bufferSize else {
            throw PersistenceError.invalidCheckpoint("bufferSize mismatch")
        }
        guard meta.optimizeMemoryUsage == config.optimizeMemoryUsage else {
            throw PersistenceError.invalidCheckpoint("optimizeMemoryUsage mismatch")
        }
        guard meta.handleTimeoutTermination == config.handleTimeoutTermination else {
            throw PersistenceError.invalidCheckpoint("handleTimeoutTermination mismatch")
        }
        guard meta.frameStack == config.frameStack else {
            throw PersistenceError.invalidCheckpoint("frameStack mismatch")
        }
        guard (0..<bufferSize).contains(meta.position) else {
            throw PersistenceError.invalidCheckpoint("position out of range")
        }
        if let runs = meta.runs {
            let starts = runs.map(\.start)
            guard starts.first == 0, zip(starts, starts.dropFirst()).allSatisfy(<),
                starts.allSatisfy({ $0 <= meta.count }), runs.allSatisfy({ $0.numEnvs >= 0 })
            else {
                throw PersistenceError.invalidCheckpoint("runs out of order")
            }
        }
    }

    /// Reads a field and fills the rows that the file doesn't have with zeros.
    private func loadColumn(
        _ name: String, from url: URL, rowShape: [Int], dtype: DType
    ) throws -> ReplayColumn {
        let data = try Self.loadArray(name, from: url)
        guard Array(data.shape.dropFirst()) == rowShape, data.ndim == rowShape.count + 1 else {
            throw PersistenceError.invalidCheckpoint("\(name) shape mismatch")
        }
        guard data.dtype == dtype else {
            throw PersistenceError.invalidCheckpoint("\(name) dtype mismatch")
        }
        var column = ReplayColumn(rows: bufferSize, rowShape: rowShape, dtype: dtype)
        column.write(data, rows: 0..<min(data.dim(0), bufferSize), at: 0)
        return column
    }

    private func loadValues(_ name: String, from url: URL) throws -> [Float] {
        let data = try Self.loadArray(name, from: url)
        guard data.ndim == 1 else {
            throw PersistenceError.invalidCheckpoint("\(name) shape mismatch")
        }
        let values = data.asArray(Float.self).prefix(bufferSize)
        return values + Array(repeating: 0, count: bufferSize - values.count)
    }

    private func loadNextActionMasks(from url: URL) throws -> ReplayActionMasks {
        let data = try Self.loadArray("next_action_masks", from: url)
        guard data.dtype == .bool, data.ndim == 2, data.dim(1) == (actionSpace as? Discrete)?.n
        else {
            throw PersistenceError.invalidCheckpoint("next_action_masks shape mismatch")
        }
        return ReplayActionMasks(rows: bufferSize, prefix: data)
    }

    private func loadPriorities(
        _ meta: ReplayBufferMetadata, from url: URL
    ) throws -> ReplayPriorities? {
        guard let settings = meta.prioritizedReplay, let highest = meta.highestPriority else {
            return nil
        }
        let values = try loadValues("priorities", from: url)
        guard highest.isFinite, highest > 0, values.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw PersistenceError.invalidCheckpoint("priorities out of range")
        }
        return ReplayPriorities(
            rows: bufferSize, settings: settings, highest: highest, prefix: values)
    }

    private static func loadArray(_ name: String, from url: URL) throws -> MLXArray {
        let fileURL = url.appendingPathComponent("\(name).safetensors")
        guard let data = try MLX.loadArrays(url: fileURL)["data"] else {
            throw PersistenceError.invalidCheckpoint("Missing \(name).safetensors")
        }
        try MLXEval.evaluate(data)
        return data
    }
}
