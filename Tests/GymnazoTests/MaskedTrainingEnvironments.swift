@testable import Gymnazo

/// Allows two of four actions in each state and throws for the others, so a test fails when an
/// agent misses a mask or uses the mask of another state.
struct StrictMaskModel: Sendable {
    static let stateCount = 5
    static let actionCount = 4
    static let episodeLength = 7

    /// Whether episodes end with `terminated` or with `truncated`.
    let terminates: Bool
    private(set) var state = 0
    private var steps = 0

    init(terminates: Bool) {
        self.terminates = terminates
    }

    var isOver: Bool { steps == Self.episodeLength }

    /// A terminated episode has no allowed action left.
    var info: ValueInfo {
        let mask = Self.mask(state).map { $0 && !(isOver && terminates) }
        return [EnvInfoKey.actionMask: .multiBinary(mask)]
    }

    static func mask(_ state: Int) -> [Bool] {
        (0..<actionCount).map { ($0 + state).isMultiple(of: 2) }
    }

    mutating func reset() {
        state = 0
        steps = 0
    }

    mutating func step(_ action: Int) throws {
        guard Self.mask(state)[action] else {
            throw GymnazoError.invalidAction("Action \(action) is not allowed in state \(state).")
        }
        state = (state + action + 1) % Self.stateCount
        steps += 1
    }
}

/// ``StrictMaskModel`` with a discrete observation, for tabular agents.
struct StrictMaskTableEnvironment: ValueEnvironment {
    let valueObservationSpace: DiscreteValueSpace
    let valueActionSpace: DiscreteValueSpace
    private var model: StrictMaskModel

    init(terminates: Bool = true) throws {
        valueObservationSpace = try DiscreteValueSpace(n: StrictMaskModel.stateCount)
        valueActionSpace = try DiscreteValueSpace(n: StrictMaskModel.actionCount)
        model = StrictMaskModel(terminates: terminates)
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<Int> {
        model.reset()
        return ValueReset(observation: model.state, info: model.info)
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<Int> {
        try model.step(action)
        return ValueStep(
            observation: model.state, reward: Double(action),
            terminated: model.isOver && model.terminates,
            truncated: model.isOver && !model.terminates, info: model.info)
    }
}

/// ``StrictMaskModel`` with a one-hot observation, for agents with networks.
struct StrictMaskBoxEnvironment: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    private var model: StrictMaskModel

    init(terminates: Bool = true) throws {
        valueObservationSpace = try BoxValueSpace(
            low: 0, high: 1, shape: [StrictMaskModel.stateCount])
        valueActionSpace = try DiscreteValueSpace(n: StrictMaskModel.actionCount)
        model = StrictMaskModel(terminates: terminates)
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        model.reset()
        return ValueReset(observation: try observation(), info: model.info)
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        try model.step(action)
        return ValueStep(
            observation: try observation(), reward: Double(action),
            terminated: model.isOver && model.terminates,
            truncated: model.isOver && !model.terminates, info: model.info)
    }

    private func observation() throws -> TensorValue<Float> {
        try TensorValue(
            (0..<StrictMaskModel.stateCount).map { $0 == model.state ? 1 : 0 },
            shape: [StrictMaskModel.stateCount])
    }
}

/// Always reports the same mask, and moves from state 0 to state 1 with a reward of 1.
struct FixedMaskEnvironment: ValueEnvironment {
    let valueObservationSpace: DiscreteValueSpace
    let valueActionSpace: DiscreteValueSpace
    let mask: SpaceValue

    init(mask: SpaceValue) throws {
        valueObservationSpace = try DiscreteValueSpace(n: 2)
        valueActionSpace = try DiscreteValueSpace(n: 2)
        self.mask = mask
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<Int> {
        ValueReset(observation: 0, info: [EnvInfoKey.actionMask: mask])
    }

    mutating func stepValue(_: Int) throws -> ValueStep<Int> {
        ValueStep(
            observation: 1, reward: 1, terminated: false, truncated: false,
            info: [EnvInfoKey.actionMask: mask])
    }
}
