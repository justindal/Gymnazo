import MLX

extension ReplayBuffer {
    mutating func addBatch(
        obs: MLXArray,
        actions actionBatch: MLXArray,
        rewards rewardBatch: MLXArray,
        nextObs: MLXArray,
        terminations: [Bool],
        truncations: [Bool],
        nextActionMasks: [[Bool]?]? = nil
    ) throws {
        let batchCount = terminations.count
        guard batchCount > 0 else { return }
        let observationBatch: MLXArray
        let nextObservationBatch: MLXArray
        if let frameStack = config.frameStack {
            let index = MLXArray(Int32(frameStack.size - 1))
            observationBatch = obs.take(index, axis: resolvedStackAxis + 1, stream: .cpu)
            nextObservationBatch = nextObs.take(index, axis: resolvedStackAxis + 1, stream: .cpu)
        } else {
            observationBatch = obs
            nextObservationBatch = nextObs
        }
        guard observationBatch.shape == [batchCount] + storageObsShape,
            nextObservationBatch.shape == observationBatch.shape,
            observationBatch.dtype == storageObsDtype,
            nextObservationBatch.dtype == storageObsDtype,
            actionBatch.shape == [batchCount, actionDim],
            rewardBatch.shape == [batchCount],
            truncations.count == batchCount,
            nextActionMasks.map({ $0.count == batchCount }) ?? true
        else {
            throw GymnazoError.invalidConfiguration(
                "Replay batch dimensions or dtypes are invalid.")
        }
        let storedActions = actionBatch.asType(.float32, stream: .cpu)
        let storedRewards = rewardBatch.asType(.float32, stream: .cpu)
        try MLXEval.evaluate(observationBatch, nextObservationBatch, storedActions, storedRewards)
        let batchRewards = storedRewards.asArray(Float.self)
        let batchDones = zip(terminations, truncations).map { $0 || $1 }
        let batchTimeouts = zip(terminations, truncations).map { !$0 && $1 }
        prepareToWrite()
        let skipped = max(0, batchCount - bufferSize)
        if batchCount >= bufferSize - position { isBufferFull = true }
        position = (position + skipped) % bufferSize
        var start = skipped
        while start < batchCount {
            let length = min(batchCount - start, bufferSize - position)
            let source = start..<(start + length)
            let destination = position..<(position + length)
            observationColumn.write(observationBatch, rows: source, at: position)
            actionColumn.write(storedActions, rows: source, at: position)
            rewardValues.replaceSubrange(destination, with: batchRewards[source])
            doneValues.replaceSubrange(destination, with: batchDones[source])
            timeoutValues.replaceSubrange(destination, with: batchTimeouts[source])
            for (row, index) in zip(destination, source) {
                writeNextActionMask(nextActionMasks?[index], at: row)
                priorities?.addTransition(at: row)
            }
            if config.optimizeMemoryUsage {
                writeLastObservation(
                    nextObservationBatch, row: start + length - 1,
                    at: (position + length) % bufferSize)
            } else {
                nextObservationColumn!.write(nextObservationBatch, rows: source, at: position)
            }
            position = (position + length) % bufferSize
            start += length
        }
        runs.write(batchCount, capacity: bufferSize)
    }
}
