import MLX

/// Throws unless the deep RL algorithms can train on observations from `space`.
///
/// ``Dict``, ``Tuple`` and ``OneOf`` samples arrive packed in one array, which no built-in network
/// can take apart, and spaces such as ``Graph`` have no fixed size. Every deep RL agent calls this
/// before it creates its networks, so it also throws where MLX can't run.
func requireTrainableObservations(_ space: any Space) throws {
    try requireMLX()
    let base = (space as? AnySpace)?.base ?? space
    if base is Dict || base is Tuple || base is OneOf {
        throw GymnazoError.invalidConfiguration(
            "The algorithm can't train on \(type(of: base)) observations directly. "
                + "Flatten them first with env.observationsFlattened().")
    }
    guard base.shape != nil else {
        throw GymnazoError.invalidConfiguration(
            "The algorithm can't train on \(type(of: base)) observations, "
                + "because they have no fixed shape.")
    }
}

/// Throws unless `space` counts its actions from 0, as the agents do.
func requireActionsFromZero(_ space: any Space) throws {
    let base = (space as? AnySpace)?.base ?? space
    let starts: [Int]
    if let discrete = base as? Discrete {
        starts = [discrete.start]
    } else if let multiDiscrete = base as? MultiDiscrete {
        starts = multiDiscrete.start.asArray(Int32.self).map(Int.init)
    } else {
        return
    }
    guard starts.allSatisfy({ $0 == 0 }) else {
        throw GymnazoError.invalidConfiguration(
            "Agents count actions from 0, but the action space starts at "
                + "\(starts.count == 1 ? "\(starts[0])" : "\(starts)"). "
                + "Use a space that starts at 0 and add the start in the environment's step.")
    }
}

/// Throws unless `environment` has the spaces an agent was built for.
func requireMatchingSpaces(
    of environment: any Env, observationSpace: any Space, actionSpace: any Space
) throws {
    try requireMatchingSpace(
        environment.observationSpace, agent: observationSpace, role: "observation")
    try requireMatchingSpace(environment.actionSpace, agent: actionSpace, role: "action")
    try requireActionsFromZero(environment.actionSpace)
}

/// Throws unless both spaces have the same shape and, for ``Discrete``, the same size.
func requireMatchingSpace(_ space: any Space, agent: any Space, role: String) throws {
    guard space.shape == agent.shape, (space as? Discrete)?.n == (agent as? Discrete)?.n else {
        throw GymnazoError.invalidConfiguration(
            "The environment's \(role) space, \(summary(of: space)), does not match the agent's, "
                + "\(summary(of: agent)).")
    }
}

private func summary(of space: any Space) -> String {
    if let discrete = space as? Discrete { return "Discrete(\(discrete.n))" }
    let shape = space.shape.map { " with shape \($0)" } ?? ""
    return "\(type(of: space))\(shape)"
}

/// Returns `observation`, or throws unless it holds one observation from `space`.
///
/// Training and evaluation check every observation of an environment with this, because MLX stops
/// the process when a network gets the wrong number of values. It reads only the shape and the data
/// type, so it does no GPU work.
@discardableResult
func requireObservation(_ observation: MLXArray, in space: any Space) throws -> MLXArray {
    try requireComputable(observation)
    let shape = space.shape ?? []
    guard observation.size == shape.reduce(1, *) else {
        throw GymnazoError.invalidState(
            "Expected an observation with shape \(shape), got \(observation.shape).")
    }
    return observation
}

/// Throws for `float64` observations, which MLX can't compute with on the GPU.
private func requireComputable(_ observation: MLXArray) throws {
    guard observation.dtype != .float64 else {
        throw GymnazoError.invalidState(
            "Observations can't be float64. Create them from Float values, "
                + "for example MLXArray([0.5] as [Float]).")
    }
}

/// Returns `observation` in the shape and data type that a policy for `space` accepts.
///
/// Image policies scale `uint8` pixels to 0 to 1, so pixels given as `Float` become `uint8` too.
///
/// - Parameter observation: One observation, flat or in the shape of `space`, or a batch of them
///   with a leading dimension.
func policyInput(_ observation: MLXArray, for space: any Space) throws -> MLXArray {
    try requireComputable(observation)
    let shape = space.shape ?? []
    if observation.size > 0 && Array(observation.shape.dropFirst()) == shape {
        return pixels(observation, for: space)
    }
    try requireObservation(observation, in: space)
    return pixels(
        observation.shape == shape ? observation : observation.reshaped(shape), for: space)
}

/// Encodes typed observations as a policy batch with a leading dimension.
func policyInput(_ observations: [TensorValue<Float>], for space: any Space) throws -> MLXArray {
    let shape = space.shape ?? []
    let size = shape.reduce(1, *)
    if let wrong = observations.first(where: { $0.elements.count != size }) {
        throw GymnazoError.invalidState(
            "Expected observations with shape \(shape), got \(wrong.shape).")
    }
    let batch = try MLXValueCodec.encodeBatch(observations)
    return pixels(batch.reshaped([observations.count] + shape), for: space)
}

private func pixels(_ observation: MLXArray, for space: any Space) -> MLXArray {
    guard space.dtype == .uint8, observation.dtype != .uint8 else { return observation }
    return MLX.clip(observation, min: 0, max: 255).asType(.uint8)
}

extension DQN {
    var networkObservationSpace: (any Space)? { qNet.observationSpace }
}

extension PPO {
    var networkObservationSpace: (any Space)? { policy.observationSpace }
}

extension SAC {
    var networkObservationSpace: (any Space)? { policy.observationSpace }
}

extension TD3 {
    var networkObservationSpace: (any Space)? { policy.observationSpace }
}

extension OffPolicyConfig {
    /// Throws when a setting would stop the process or keep the agent from training.
    func validate() throws {
        func require(_ isValid: Bool, _ message: String) throws {
            guard isValid else { throw GymnazoError.invalidConfiguration(message) }
        }
        try require(bufferSize > 0, "bufferSize must be positive, got \(bufferSize).")
        try require(batchSize > 0, "batchSize must be positive, got \(batchSize).")
        try require(learningStarts >= 0, "learningStarts can't be negative, got \(learningStarts).")
        try require((0...1).contains(tau), "tau must be between 0 and 1, got \(tau).")
        try require((0...1).contains(gamma), "gamma must be between 0 and 1, got \(gamma).")
        try require(
            targetUpdateInterval > 0,
            "targetUpdateInterval must be positive, got \(targetUpdateInterval).")
        if case .fixed(let steps) = gradientSteps {
            try require(
                steps > 0,
                "gradientSteps must be positive, got \(steps). "
                    + "Use .asCollectedSteps to match the collected steps.")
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
