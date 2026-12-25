import MLX

/// Stores off-policy transitions and samples random minibatches.
public struct ReplayBuffer: Buffer {
    /// Replay buffer settings.
    public struct Configuration: Sendable {
        /// How a frame stack is filled at the start of an episode.
        public enum FrameStackPadding: String, Sendable, Codable {
            case reset
            case zero
        }

        /// Frame stacking applied when sampling.
        public struct FrameStackConfig: Sendable, Codable, Equatable {
            /// The number of stacked frames.
            public let size: Int
            /// How the stack is filled at the start of an episode.
            public let padding: FrameStackPadding
            /// The axis frames are stacked along. Negative values count from the end.
            public let axis: Int

            /// Creates replay buffer settings. Each parameter sets the property of the same name.
            public init(size: Int, padding: FrameStackPadding = .reset, axis: Int = 0) {
                self.size = size
                self.padding = padding
                self.axis = axis
            }

            public init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                size = try container.decode(Int.self, forKey: .size)
                padding = try container.decode(FrameStackPadding.self, forKey: .padding)
                axis = try container.decodeIfPresent(Int.self, forKey: .axis) ?? 0
            }

            /// Returns ``axis`` as a non-negative axis for an array with `ndim` dimensions.
            public func resolvedAxis(ndim: Int) -> Int {
                axis >= 0 ? axis : ndim + axis
            }
        }

        public let bufferSize: Int
        /// Whether next observations are derived from the following entry instead of stored.
        public let optimizeMemoryUsage: Bool
        /// Whether truncated transitions are marked as timeouts rather than terminal.
        public let handleTimeoutTermination: Bool
        /// Frame stacking applied when sampling, or `nil`.
        public let frameStack: FrameStackConfig?
        /// The sampling seed, or `nil` for a random one.
        public let seed: UInt64?
        /// The most memory the buffer may allocate, or `nil` for the default budget.
        public let memoryBudgetBytes: Int?

        /// Creates replay buffer settings. Each parameter sets the property of the same name.
        public init(
            bufferSize: Int,
            optimizeMemoryUsage: Bool = false,
            handleTimeoutTermination: Bool = true,
            frameStack: FrameStackConfig? = nil,
            seed: UInt64? = nil,
            memoryBudgetBytes: Int? = nil
        ) {
            self.bufferSize = bufferSize
            self.optimizeMemoryUsage = optimizeMemoryUsage
            self.handleTimeoutTermination = handleTimeoutTermination
            self.frameStack = frameStack
            self.seed = seed
            self.memoryBudgetBytes = memoryBudgetBytes
        }
    }

    /// A sampled minibatch.
    public struct Sample {
        /// The observations.
        public let obs: MLXArray
        /// The actions.
        public let actions: MLXArray
        /// The rewards.
        public let rewards: MLXArray
        /// The next observations.
        public let nextObs: MLXArray
        /// Whether each transition ended its episode.
        public let dones: MLXArray
        /// Whether each transition ended by truncation.
        public let timeouts: MLXArray
        /// The actions that each next state allows, or `nil` when no transition came with a mask.
        let nextActionMasks: MLXArray?
        /// The discount of the value of each next state, or `nil` for the usual one-step discount.
        let discounts: MLXArray?
        /// The weight of each transition in the loss, or `nil` without prioritized replay.
        let weights: MLXArray?
        /// The numbers of the transitions, as ``ReplayRuns`` counts them, to update their
        /// priorities.
        let transitions: [Int]
    }

    /// The buffer settings.
    public let config: Configuration
    public var bufferSize: Int { config.bufferSize }
    public let observationSpace: any Space
    public let actionSpace: any Space
    /// The number of sub-environments.
    public let numEnvs: Int
    /// The requested and effective capacity.
    public let allocationInfo: ReplayBufferAllocationInfo

    var observationColumn: ReplayColumn
    /// `nil` when next observations are read from the following entry.
    var nextObservationColumn: ReplayColumn?
    var actionColumn: ReplayColumn
    var rewardValues: [Float]
    var doneValues: [Bool]
    var timeoutValues: [Bool]
    /// `nil` until a transition comes with a mask, so other environments need no memory for it.
    var nextActionMasks: ReplayActionMasks?
    var runs: ReplayRuns
    /// `nil` without prioritized replay.
    var priorities: ReplayPriorities?

    var observations: MLXArray { observationColumn.prefix(bufferSize) }
    var nextObservations: MLXArray? { nextObservationColumn?.prefix(bufferSize) }
    var rewards: MLXArray { MLXArray(rewardValues) }
    var dones: MLXArray { Self.flags(doneValues) }
    var timeouts: MLXArray { Self.flags(timeoutValues) }

    var position: Int = 0
    var isBufferFull: Bool = false
    private var randomGenerator: SeededGenerator
    let storageObsShape: [Int]
    let storageObsDtype: DType
    let actionDim: Int
    let resolvedStackAxis: Int

    public var count: Int { isBufferFull ? bufferSize : position }

    /// Creates an empty buffer.
    ///
    /// - Throws: ``GymnazoError`` when a setting is invalid or the spaces are unsupported.
    public init(
        observationSpace: any Space,
        actionSpace: any Space,
        config: Configuration,
        numEnvs: Int = 1
    ) throws {
        try config.validate()
        guard numEnvs > 0 else {
            throw GymnazoError.invalidConfiguration("numEnvs must be positive, got \(numEnvs).")
        }

        let storageObsShape = Self.storageObservationShape(
            observationSpace: observationSpace,
            frameStack: config.frameStack
        )
        let storageObsDtype = observationSpace.dtype ?? .float32
        let actionDim = bufferActionDim(for: actionSpace)
        let resolved = try ReplayBufferSizing.resolve(
            config: config,
            storageObsShape: storageObsShape,
            storageObsDtype: storageObsDtype,
            actionDim: actionDim
        )
        if numEnvs > 1 && (resolved.config.optimizeMemoryUsage || resolved.config.frameStack != nil)
        {
            throw GymnazoError.invalidConfiguration(
                "Multi-environment replay requires independent next observations and uncompressed frames."
            )
        }

        let resolvedAxis: Int
        if let frameStack = resolved.config.frameStack,
            let obsNdim = observationSpace.shape?.count
        {
            resolvedAxis = frameStack.resolvedAxis(ndim: obsNdim)
        } else {
            resolvedAxis = 0
        }

        self.observationSpace = observationSpace
        self.actionSpace = actionSpace
        self.config = resolved.config
        self.allocationInfo = resolved.info
        self.numEnvs = numEnvs
        self.storageObsShape = storageObsShape
        self.storageObsDtype = storageObsDtype
        self.actionDim = actionDim
        self.resolvedStackAxis = resolvedAxis

        let rows = resolved.config.bufferSize
        observationColumn = ReplayColumn(
            rows: rows, rowShape: storageObsShape, dtype: storageObsDtype)
        nextObservationColumn = resolved.config.optimizeMemoryUsage ? nil : observationColumn
        actionColumn = ReplayColumn(rows: rows, rowShape: [actionDim], dtype: .float32)
        rewardValues = Array(repeating: 0, count: rows)
        doneValues = Array(repeating: false, count: rows)
        timeoutValues = doneValues
        runs = ReplayRuns(numEnvs: numEnvs)
        self.randomGenerator = SeededGenerator(
            seed: resolved.config.seed ?? UInt64.random(in: 0...UInt64.max))
    }

    public mutating func reset() {
        observationColumn = ReplayColumn(
            rows: bufferSize, rowShape: storageObsShape, dtype: storageObsDtype)
        nextObservationColumn = config.optimizeMemoryUsage ? nil : observationColumn
        actionColumn = ReplayColumn(rows: bufferSize, rowShape: [actionDim], dtype: .float32)
        rewardValues = Array(repeating: 0, count: bufferSize)
        doneValues = Array(repeating: false, count: bufferSize)
        timeoutValues = doneValues
        nextActionMasks = nil
        runs = ReplayRuns(numEnvs: numEnvs)
        priorities = priorities.map { ReplayPriorities(rows: bufferSize, settings: $0.settings) }

        position = 0
        isBufferFull = false
        randomGenerator = SeededGenerator(seed: config.seed ?? UInt64.random(in: 0...UInt64.max))
    }

    /// Starts a new run, in which `numEnvs` environments take turns.
    ///
    /// Call this after resetting the environments. The transitions before it may belong to an
    /// episode that never ended.
    mutating func beginRun(numEnvs: Int) {
        runs.begin(numEnvs: numEnvs)
    }

    /// Turns prioritized replay on with `settings`, or off with `nil`.
    ///
    /// Transitions that have no priority yet get the one of a new transition.
    mutating func prioritize(_ settings: PrioritizedReplay?) {
        guard let settings else {
            priorities = nil
            return
        }
        guard priorities == nil else {
            priorities?.settings = settings
            return
        }
        priorities = ReplayPriorities(rows: bufferSize, settings: settings)
        let first = runs.written - transitionLimit
        for transition in max(0, first, runs.written - count)..<runs.written
        where runs.run(of: transition).numEnvs > 0 {
            let row = row(of: transition)
            priorities?.addTransition(at: row)
        }
    }

    /// Sets the priorities of sampled transitions from the errors of their predictions, and skips
    /// the ones that were overwritten since.
    mutating func updatePriorities(of transitions: [Int], errors: [Float]) {
        for (transition, error) in zip(transitions, errors)
        where transition >= runs.written - transitionLimit {
            let row = row(of: transition)
            priorities?.update(error: error, at: row)
        }
    }

    /// Makes room for the first transition of a run.
    ///
    /// With `optimizeMemoryUsage`, the row to write already holds the next observation of the last
    /// transition. If that transition didn't end its episode, the row is kept as it is.
    mutating func prepareToWrite() {
        guard config.optimizeMemoryUsage, runs.isBetweenRuns else { return }
        guard !doneValues[previousIndex(position)] else { return }
        runs.writeLastObservation()
        position = (position + 1) % bufferSize
        if position == 0 { isBufferFull = true }
    }

    /// Adds one transition.
    ///
    /// - Throws: ``GymnazoError`` when the observation or action does not match the buffer's spaces.
    public mutating func add(
        obs: MLXArray,
        action: MLXArray,
        reward: MLXArray,
        nextObs: MLXArray,
        terminated: Bool,
        truncated: Bool
    ) throws {
        try add(
            obs: obs, action: action, reward: reward, nextObs: nextObs, terminated: terminated,
            truncated: truncated, nextActionMask: nil)
    }

    /// Adds one transition with the mask of its next state.
    mutating func add(
        obs: MLXArray,
        action: MLXArray,
        reward: MLXArray,
        nextObs: MLXArray,
        terminated: Bool,
        truncated: Bool,
        nextActionMask: [Bool]?
    ) throws {
        let storedObs = toStoredObservation(obs)
        let storedNextObs = toStoredObservation(nextObs)
        try validateStoredObs(storedObs)
        try validateStoredObs(storedNextObs)
        try validateAction(action)
        let storedAction = action.asType(.float32, stream: .cpu)
        let storedReward = reward.asType(.float32, stream: .cpu)
        try MLXEval.evaluate(storedObs, storedNextObs, storedAction, storedReward)

        prepareToWrite()
        observationColumn.write(storedObs, rows: 0..<1, at: position)
        actionColumn.write(storedAction, rows: 0..<1, at: position)
        rewardValues[position] = storedReward.item(Float.self)
        doneValues[position] = terminated || truncated
        timeoutValues[position] = truncated && !terminated
        writeNextActionMask(nextActionMask, at: position)
        priorities?.addTransition(at: position)

        if config.optimizeMemoryUsage {
            writeLastObservation(storedNextObs, row: 0, at: (position + 1) % bufferSize)
        } else {
            nextObservationColumn!.write(storedNextObs, rows: 0..<1, at: position)
        }

        position = (position + 1) % bufferSize
        runs.write(1, capacity: bufferSize)
        if position == 0 { isBufferFull = true }
    }

    /// Stores a next observation in the row after its transition, which ends the transition there.
    mutating func writeLastObservation(_ observations: MLXArray, row: Int, at index: Int) {
        observationColumn.write(observations, rows: row..<(row + 1), at: index)
        priorities?.removeTransition(at: index)
    }

    mutating func writeNextActionMask(_ mask: [Bool]?, at row: Int) {
        if nextActionMasks == nil {
            guard let mask else { return }
            nextActionMasks = ReplayActionMasks(rows: bufferSize, actionCount: mask.count)
        }
        nextActionMasks?.write(mask, at: row)
    }

    public mutating func sample(_ batchSize: Int) throws -> Sample {
        precondition(batchSize > 0)
        precondition(count >= batchSize)
        let rawIndices = try sampleIndices(
            batchSize: batchSize,
            generator: &randomGenerator
        )
        return sample(indices: rawIndices)
    }

    /// Samples transitions that reach up to `steps` steps ahead.
    ///
    /// `rewards` holds the discounted sum of the rewards on the way, and the next observations,
    /// flags and masks are those of the last step. A transition reaches less far when its episode
    /// ends or was only stored up to there.
    ///
    /// - Parameter beta: How much the weights make up for prioritized replay.
    mutating func sample(
        _ batchSize: Int, steps: Int, gamma: Float, beta: Double = 1
    ) throws -> Sample {
        precondition(batchSize > 0)
        precondition(count >= batchSize)
        let indices = try sampleIndices(batchSize: batchSize, generator: &randomGenerator)
        let returns =
            steps > 1 ? indices.map { nStepReturn(from: $0, steps: steps, gamma: gamma) } : nil
        return sample(
            indices: indices, returns: returns,
            weights: priorities?.weights(of: indices, beta: beta))
    }

    public mutating func sample(_ batchSize: Int, key: MLXArray) throws -> Sample {
        precondition(batchSize > 0)
        precondition(count >= batchSize)

        let keyValues = key.asArray(UInt32.self)
        let seed = keyValues.reduce(UInt64(0)) { partialResult, value in
            (partialResult << 32) ^ UInt64(value)
        }
        var generator = SeededGenerator(seed: seed)
        let rawIndices = try sampleIndices(
            batchSize: batchSize,
            generator: &generator
        )
        return sample(indices: rawIndices)
    }

    private func sample(
        indices: [Int], returns: [NStepReturn]? = nil, weights: [Float]? = nil
    ) -> Sample {
        let batchShape = [indices.count]
        let lastIndices = returns?.map(\.lastIndex) ?? indices
        let nextObsColumn = nextObservationColumn ?? observationColumn
        let nextIndices =
            config.optimizeMemoryUsage ? lastIndices.map { ($0 + 1) % bufferSize } : lastIndices

        let obsBatch: MLXArray
        let nextObsBatch: MLXArray
        if let frameStack = config.frameStack {
            let stackShape = [indices.count, frameStack.size]
            let frames = indices.map { stackedFrames(endingAt: $0, frameStack: frameStack) }
            let stacks = observationColumn.gather(frames.flatMap(\.self), leadingShape: stackShape)
            let lastFrames =
                returns == nil
                ? frames : lastIndices.map { stackedFrames(endingAt: $0, frameStack: frameStack) }
            let recentFrames = observationColumn.gather(
                lastFrames.flatMap { $0.dropFirst() },
                leadingShape: [indices.count, frameStack.size - 1])
            let nextFrames = nextObsColumn.gather(nextIndices, leadingShape: [indices.count, 1])
            let nextStacks = MLX.concatenated([recentFrames, nextFrames], axis: 1)
            // Moving the axis, unlike swapping it, keeps the frame's own axes in order.
            obsBatch = stacks.movedAxis(source: 1, destination: resolvedStackAxis + 1)
            nextObsBatch = nextStacks.movedAxis(source: 1, destination: resolvedStackAxis + 1)
        } else {
            obsBatch = observationColumn.gather(indices, leadingShape: batchShape)
            nextObsBatch = nextObsColumn.gather(nextIndices, leadingShape: batchShape)
        }

        return Sample(
            obs: obsBatch,
            actions: actionColumn.gather(indices, leadingShape: batchShape),
            rewards: MLXArray(returns?.map(\.reward) ?? indices.map { rewardValues[$0] }),
            nextObs: nextObsBatch,
            dones: Self.flags(
                lastIndices.map {
                    doneValues[$0] && !(config.handleTimeoutTermination && timeoutValues[$0])
                }),
            timeouts: Self.flags(lastIndices.map { timeoutValues[$0] }),
            nextActionMasks: nextActionMasks?.gather(lastIndices),
            discounts: returns.map { MLXArray($0.map(\.discount)) },
            weights: weights.map { MLXArray($0) },
            transitions: priorities == nil ? [] : indices.map(transition)
        )
    }

    private struct NStepReturn {
        /// The row of the last step.
        var lastIndex: Int
        /// The discounted sum of the rewards up to the last step.
        var reward: Float
        /// The discount of the value of the state after the last step.
        var discount: Float
    }

    private func nStepReturn(from index: Int, steps: Int, gamma: Float) -> NStepReturn {
        let first = transition(at: index)
        let run = runs.run(of: first)
        var result = NStepReturn(lastIndex: index, reward: rewardValues[index], discount: gamma)
        for step in 1..<steps {
            guard !doneValues[result.lastIndex],
                first + step * run.numEnvs < run.transitions.upperBound
            else { break }
            result.lastIndex = (result.lastIndex + run.numEnvs) % bufferSize
            result.reward += result.discount * rewardValues[result.lastIndex]
            result.discount *= gamma
        }
        return result
    }

    /// Returns the rows of the frame stack that ends at `index`, oldest first, with `nil` for a
    /// frame of zeros.
    private func stackedFrames(
        endingAt index: Int, frameStack: Configuration.FrameStackConfig
    ) -> [Int?] {
        var oldest = index
        var frames: [Int?] = [index]
        while frames.count < frameStack.size, !isEpisodeStart(oldest) {
            oldest = previousIndex(oldest)
            frames.append(oldest)
        }
        let padding = frameStack.padding == .zero ? nil : oldest
        while frames.count < frameStack.size { frames.append(padding) }
        return frames.reversed()
    }

    private static func flags(_ values: [Bool]) -> MLXArray {
        MLXArray(values.map { $0 ? Float(1) : 0 })
    }

    private func isEpisodeStart(_ index: Int) -> Bool {
        let oldestValidIndex = config.optimizeMemoryUsage ? (position + 1) % bufferSize : position
        if isBufferFull, index == oldestValidIndex { return true }
        let transition = transition(at: index)
        return transition == runs.run(of: transition).transitions.lowerBound
            || doneValues[previousIndex(index)]
    }

    /// The number of the transition in a row, as ``ReplayRuns`` counts them.
    private func transition(at index: Int) -> Int {
        let newest = previousIndex(position)
        return runs.written - 1 - (newest - index + bufferSize) % bufferSize
    }

    /// The row of a transition that is still in the buffer.
    private func row(of transition: Int) -> Int {
        let age = runs.written - 1 - transition
        return (previousIndex(position) - age + bufferSize) % bufferSize
    }

    /// The most transitions that the buffer can hold with their next observations.
    private var transitionLimit: Int {
        config.optimizeMemoryUsage ? bufferSize - 1 : bufferSize
    }

    private static func storageObservationShape(
        observationSpace: any Space,
        frameStack: Configuration.FrameStackConfig?
    ) -> [Int] {
        let shape = observationSpace.shape ?? [1]
        guard let frameStack else { return shape }
        precondition(!shape.isEmpty)
        let axis = frameStack.resolvedAxis(ndim: shape.count)
        precondition(
            shape[axis] == frameStack.size,
            "frameStack size \(frameStack.size) does not match observation shape \(shape) at axis \(axis)"
        )
        var result = shape
        result.remove(at: axis)
        return result
    }

    private func validateStoredObs(_ obs: MLXArray) throws {
        guard obs.shape == storageObsShape else {
            throw GymnazoError.invalidConfiguration(
                "Expected observation shape \(storageObsShape), got \(obs.shape)"
            )
        }
        guard obs.dtype == storageObsDtype else {
            throw GymnazoError.invalidConfiguration(
                "Expected observation dtype \(storageObsDtype), got \(obs.dtype)"
            )
        }
    }

    private func validateAction(_ action: MLXArray) throws {
        guard action.size == actionDim else {
            throw GymnazoError.invalidAction(
                "Expected action dimension \(actionDim), got \(action.size)"
            )
        }
    }

    private func sampleIndices(
        batchSize: Int,
        generator: inout SeededGenerator
    ) throws -> [Int] {
        if let priorities { return priorities.sample(batchSize, using: &generator) }
        var indices = (0..<batchSize).map { _ in randomIndex(using: &generator) }
        if runs.hasRowsWithoutTransition {
            // The newest row always holds a transition, so this ends.
            for position in indices.indices {
                while runs.run(of: transition(at: indices[position])).numEnvs == 0 {
                    indices[position] = randomIndex(using: &generator)
                }
            }
        }
        return indices
    }

    private func randomIndex(using generator: inout SeededGenerator) -> Int {
        // With `optimizeMemoryUsage`, a full buffer has no next observation for the oldest row.
        let skipsOldest = config.optimizeMemoryUsage && isBufferFull
        let upperBound = skipsOldest ? bufferSize - 1 : count
        let index = min(
            Int(generator.uniform(in: 0...1) * Float(upperBound)), upperBound - 1)
        return skipsOldest && index >= position ? index + 1 : index
    }

    private func toStoredObservation(_ obs: MLXArray) -> MLXArray {
        guard let frameStack = config.frameStack else { return obs }
        return obs.take(MLXArray(Int32(frameStack.size - 1)), axis: resolvedStackAxis, stream: .cpu)
    }

    private func previousIndex(_ index: Int) -> Int {
        (index - 1 + bufferSize) % bufferSize
    }
}

private func bufferActionDim(for actionSpace: any Space) -> Int {
    if let box = boxSpace(from: actionSpace) {
        return box.shape?.reduce(1, *) ?? 1
    }
    if actionSpace is Discrete {
        return 1
    }
    if let multiDiscrete = actionSpace as? MultiDiscrete {
        return multiDiscrete.shape?.reduce(1, *) ?? 1
    }
    if let multiBinary = actionSpace as? MultiBinary {
        return multiBinary.shape?.reduce(1, *) ?? 1
    }
    return actionSpace.shape?.reduce(1, *) ?? 1
}

extension ReplayBuffer.Configuration {
    /// Throws when a buffer can't be created with these settings.
    fileprivate func validate() throws {
        func require(_ isValid: Bool, _ message: String) throws {
            guard isValid else { throw GymnazoError.invalidConfiguration(message) }
        }
        try require(bufferSize > 0, "bufferSize must be positive, got \(bufferSize).")
        if let memoryBudgetBytes {
            try require(
                memoryBudgetBytes > 0,
                "memoryBudgetBytes must be positive, got \(memoryBudgetBytes).")
        }
        if let frameStack {
            try require(
                frameStack.size > 1, "A frame stack needs at least 2 frames, got \(frameStack.size).")
        }
        if optimizeMemoryUsage {
            try require(
                !handleTimeoutTermination,
                "optimizeMemoryUsage can't be combined with handleTimeoutTermination. "
                    + "Turn one of them off.")
            try require(bufferSize > 1, "optimizeMemoryUsage needs a bufferSize above 1.")
        }
    }
}
