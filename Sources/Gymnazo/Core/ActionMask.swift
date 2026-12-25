import MLX

extension Reset {
    /// Which actions are allowed next, one flag per action, or `nil` when the environment doesn't
    /// report an ``EnvInfoKey/actionMask``.
    public var actionMask: [Bool]? { info[EnvInfoKey.actionMask]?.flags }
}

extension Step {
    /// Which actions are allowed next, one flag per action, or `nil` when the environment doesn't
    /// report an ``EnvInfoKey/actionMask``.
    public var actionMask: [Bool]? { info[EnvInfoKey.actionMask]?.flags }
}

extension ValueReset {
    /// Which actions are allowed next, one flag per action, or `nil` when the environment doesn't
    /// report an ``EnvInfoKey/actionMask``.
    public var actionMask: [Bool]? { info[EnvInfoKey.actionMask]?.flags }
}

extension ValueStep {
    /// Which actions are allowed next, one flag per action, or `nil` when the environment doesn't
    /// report an ``EnvInfoKey/actionMask``.
    public var actionMask: [Bool]? { info[EnvInfoKey.actionMask]?.flags }
}

/// Returns `mask` when it has one flag per action and allows at least one.
///
/// - Parameters:
///   - mask: The mask, or `nil` for a value that isn't a list of flags.
///   - count: The number of actions, or 0 when the action space isn't ``Discrete``.
///   - terminated: Whether the episode is over. No action may be left then, and the result allows
///     all of them, because nothing is chosen from it.
/// - Throws: ``GymnazoError/invalidState(_:)`` when the mask can't be used.
func checkedActionMask(
    _ mask: [Bool]?, count: Int, terminated: Bool = false
) throws -> [Bool] {
    guard count > 0 else {
        throw GymnazoError.invalidState(
            "Action masks need a Discrete action space. To train without the environment's mask, turn usesActionMasks off."
        )
    }
    guard let mask else {
        throw GymnazoError.invalidState(
            "An action mask must be a list of true and false, or of ones and zeros.")
    }
    guard mask.count == count else {
        throw GymnazoError.invalidState(
            "An action mask needs one value for each of the \(count) actions, got \(mask.count).")
    }
    if mask.contains(true) { return mask }
    guard terminated else {
        throw GymnazoError.invalidState(
            "The action mask allows no action, but the episode has not terminated.")
    }
    return [Bool](repeating: true, count: count)
}

/// The masks as one row per environment, or `nil` when no environment reports one.
///
/// - Parameters:
///   - masks: Checked masks, or `nil` for an environment where every action is allowed.
///   - count: The number of actions.
func actionMaskRows(_ masks: [[Bool]?], count: Int) -> MLXArray? {
    guard masks.contains(where: { $0 != nil }) else { return nil }
    let all = [Bool](repeating: true, count: count)
    return MLXArray(masks.flatMap { $0 ?? all }, [masks.count, count])
}

extension Info {
    /// The checked action mask, or `nil` when the environment reports none.
    func actionMask(count: Int, terminated: Bool = false) throws -> [Bool]? {
        guard let value = self[EnvInfoKey.actionMask] else { return nil }
        return try checkedActionMask(value.flags, count: count, terminated: terminated)
    }
}

extension Step {
    /// The checked mask of the state that the action led to, or `nil` when there is none.
    ///
    /// An environment that has already reset itself reports the mask of the new episode in `info`,
    /// and keeps the last one of the ended episode in its final info.
    func nextActionMask(count: Int) throws -> [Bool]? {
        guard info[EnvInfoKey.finalObservation] != nil,
            let final = info[EnvInfoKey.finalInfo]?.object
        else { return try info.actionMask(count: count, terminated: terminated) }
        guard let value = final[EnvInfoKey.actionMask] else { return nil }
        return try checkedActionMask(value.flags, count: count, terminated: terminated)
    }
}

extension [String: SpaceValue] {
    /// The checked action mask, or `nil` when the environment reports none.
    func actionMask(count: Int, terminated: Bool = false) throws -> [Bool]? {
        guard let value = self[EnvInfoKey.actionMask] else { return nil }
        return try checkedActionMask(value.flags, count: count, terminated: terminated)
    }
}

extension InfoValue {
    /// The flags of a list or tensor of Booleans or integers, or `nil` for other values.
    fileprivate var flags: [Bool]? {
        switch self {
        case .array(let values):
            let flags = values.compactMap { $0.bool ?? $0.int.map { $0 != 0 } }
            return flags.count == values.count ? flags : nil
        case .tensor(let array):
            return (array.dtype == .bool ? array : array.asType(.bool, stream: .cpu))
                .asArray(Bool.self)
        case .sendable(let value):
            return value as? [Bool] ?? (value as? [Int])?.map { $0 != 0 }
        default:
            return nil
        }
    }
}

extension SpaceValue {
    /// The flags of a list or tensor of Booleans or integers, or `nil` for other values.
    fileprivate var flags: [Bool]? {
        switch self {
        case .multiBinary(let values): return values
        case .multiDiscrete(let values): return values.map { $0 != 0 }
        case .boolTensor(let tensor): return tensor.elements
        case .intTensor(let tensor): return tensor.elements.map { $0 != 0 }
        default: return nil
        }
    }
}
