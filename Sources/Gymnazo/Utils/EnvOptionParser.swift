/// Validates and reads environment creation options for the bundled registrations.
///
/// Gymnasium raises on unexpected keyword arguments; the bundled MLX and typed
/// registries use these helpers so unknown keys and mistyped values throw
/// ``GymnazoError/invalidConfiguration(_:)`` instead of being ignored.
enum EnvOptionParser {
    /// Throws when `options` contains keys outside `supported`.
    static func validate(
        _ options: EnvOptions,
        supported: Set<String>,
        environment: String
    ) throws {
        let unsupported = Set(options.storage.keys).subtracting(supported)
        guard unsupported.isEmpty else {
            throw GymnazoError.invalidConfiguration(
                "\(environment) does not support creation options: \(unsupported.sorted().joined(separator: ", "))."
            )
        }
    }

    static func bool(_ options: EnvOptions, _ key: String, default defaultValue: Bool) throws -> Bool {
        guard let value = options[key] else { return defaultValue }
        guard let result = value as? Bool else {
            throw GymnazoError.invalidConfiguration("\(key) must be a Boolean.")
        }
        return result
    }

    static func int(_ options: EnvOptions, _ key: String, default defaultValue: Int) throws -> Int {
        guard let value = options[key] else { return defaultValue }
        guard let result = value as? Int else {
            throw GymnazoError.invalidConfiguration("\(key) must be an integer.")
        }
        return result
    }

    static func double(
        _ options: EnvOptions,
        _ key: String,
        default defaultValue: Double
    ) throws -> Double {
        guard let value = options[key] else { return defaultValue }
        guard let result = numeric(value), result.isFinite else {
            throw GymnazoError.invalidConfiguration("\(key) must be a finite number.")
        }
        return result
    }

    static func float(_ options: EnvOptions, _ key: String, default defaultValue: Float) throws -> Float {
        Float(try double(options, key, default: Double(defaultValue)))
    }

    /// Reads a number in `0...1`.
    static func probability(
        _ options: EnvOptions,
        _ key: String,
        default defaultValue: Double
    ) throws -> Double {
        let value = try double(options, key, default: defaultValue)
        guard (0...1).contains(value) else {
            throw GymnazoError.invalidConfiguration("\(key) must be between zero and one.")
        }
        return value
    }

    static func string(
        _ options: EnvOptions,
        _ key: String,
        default defaultValue: String
    ) throws -> String {
        guard let value = options[key] else { return defaultValue }
        guard let result = value as? String else {
            throw GymnazoError.invalidConfiguration("\(key) must be a String.")
        }
        return result
    }

    static func stringArray(_ options: EnvOptions, _ key: String) throws -> [String]? {
        guard let value = options[key] else { return nil }
        guard let result = value as? [String] else {
            throw GymnazoError.invalidConfiguration("\(key) must be an array of Strings.")
        }
        return result
    }

    /// Reads `render_mode` from a ``RenderMode`` or its Gymnasium string value.
    static func renderMode(_ options: EnvOptions) throws -> RenderMode? {
        guard let value = options["render_mode"] else { return nil }
        if let mode = value as? RenderMode { return mode }
        if let raw = value as? String, let mode = RenderMode(rawValue: raw) { return mode }
        throw GymnazoError.invalidConfiguration(
            "render_mode must be one of \(RenderMode.allCases.map(\.rawValue).joined(separator: ", "))."
        )
    }

    /// Reads FrozenLake's `reward_schedule` as three numbers: goal, hole, frozen.
    static func rewardSchedule(_ options: EnvOptions) throws -> FrozenLakeRewardSchedule {
        guard let value = options["reward_schedule"] else { return .standard }
        if let schedule = value as? FrozenLakeRewardSchedule { return schedule }
        let values: [Double]?
        switch value {
        case let doubles as [Double]: values = doubles
        case let floats as [Float]: values = floats.map(Double.init)
        case let ints as [Int]: values = ints.map(Double.init)
        case let tuple as (Double, Double, Double): values = [tuple.0, tuple.1, tuple.2]
        case let tuple as (Int, Int, Int): values = [Double(tuple.0), Double(tuple.1), Double(tuple.2)]
        default: values = nil
        }
        guard let values, values.count == 3, values.allSatisfy(\.isFinite) else {
            throw GymnazoError.invalidConfiguration(
                "reward_schedule must be three finite numbers: goal, hole, frozen."
            )
        }
        return FrozenLakeRewardSchedule(goal: values[0], hole: values[1], frozen: values[2])
    }

    private static func numeric(_ value: any Sendable) -> Double? {
        switch value {
        case let double as Double: return double
        case let float as Float: return Double(float)
        case let int as Int: return Double(int)
        default: return nil
        }
    }
}
