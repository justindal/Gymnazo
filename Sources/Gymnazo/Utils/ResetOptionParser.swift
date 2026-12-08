/// Reads Gymnasium-style reset options for the classic-control environments.
///
/// Mirrors Gymnasium's `maybe_parse_reset_bounds` and `verify_number_and_cast`:
/// numeric values may be `Float`, `Double` or `Int`, missing keys fall back to
/// the environment's defaults, and bad values throw
/// ``GymnazoError/invalidConfiguration(_:)`` instead of being silently ignored.
enum ResetOptionParser {
    /// Reads `low` and `high` from MLX-path reset options.
    static func bounds(
        _ options: EnvOptions?,
        low defaultLow: Float,
        high defaultHigh: Float
    ) throws -> ClosedRange<Float> {
        let low = try scalar(options?["low"], key: "low", default: defaultLow)
        let high = try scalar(options?["high"], key: "high", default: defaultHigh)
        return try ordered(low: low, high: high)
    }

    /// Reads `low` and `high` from typed-path reset options, rejecting other keys.
    static func bounds(
        _ options: ValueResetOptions?,
        low defaultLow: Float,
        high defaultHigh: Float,
        environment: String
    ) throws -> ClosedRange<Float> {
        let options = options ?? [:]
        try validate(options, supported: ["low", "high"], environment: environment)
        let low = try scalar(options["low"], key: "low", default: defaultLow)
        let high = try scalar(options["high"], key: "high", default: defaultHigh)
        return try ordered(low: low, high: high)
    }

    /// Reads a finite, non-negative half-width such as Pendulum's `x_init`.
    static func halfWidth(
        _ options: EnvOptions?,
        _ key: String,
        default defaultValue: Float
    ) throws -> Float {
        let value = try scalar(options?[key], key: key, default: defaultValue)
        guard value >= 0 else {
            throw GymnazoError.invalidConfiguration("\(key) must be finite and non-negative.")
        }
        return value
    }

    static func scalar(
        _ value: (any Sendable)?,
        key: String,
        default defaultValue: Float
    ) throws -> Float {
        guard let value else { return defaultValue }
        let result: Float
        switch value {
        case let float as Float: result = float
        case let double as Double: result = Float(double)
        case let int as Int: result = Float(int)
        default:
            throw GymnazoError.invalidConfiguration("\(key) must be a number.")
        }
        guard result.isFinite else {
            throw GymnazoError.invalidConfiguration("\(key) must be finite.")
        }
        return result
    }

    static func scalar(
        _ value: SpaceValue?,
        key: String,
        default defaultValue: Float
    ) throws -> Float {
        let result: Float
        switch value {
        case nil:
            return defaultValue
        case .double(let value):
            result = Float(value)
        case .discrete(let value):
            result = Float(value)
        case .continuous(let values, let shape) where shape == [1] && values.count == 1:
            result = values[0]
        case .floatTensor(let value) where value.shape == [1] && value.count == 1:
            result = value.elements[0]
        default:
            throw GymnazoError.invalidConfiguration("\(key) must be a scalar.")
        }
        guard result.isFinite else {
            throw GymnazoError.invalidConfiguration("\(key) must be finite.")
        }
        return result
    }

    private static func validate(
        _ options: ValueResetOptions,
        supported: Set<String>,
        environment: String
    ) throws {
        let unsupported = Set(options.keys).subtracting(supported)
        guard unsupported.isEmpty else {
            throw GymnazoError.invalidConfiguration(
                "\(environment) does not support reset options: \(unsupported.sorted().joined(separator: ", "))."
            )
        }
    }

    private static func ordered(low: Float, high: Float) throws -> ClosedRange<Float> {
        guard low <= high else {
            throw GymnazoError.invalidConfiguration("Reset bound low must not exceed high.")
        }
        return low...high
    }
}
