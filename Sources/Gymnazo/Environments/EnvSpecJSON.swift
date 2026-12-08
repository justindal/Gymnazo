//
// EnvSpecJSON.swift
//

import Foundation

extension EnvSpec {
    /// Encodes the spec as JSON, like Gymnasium's `EnvSpec.to_json`.
    ///
    /// The entry point and wrapper entry points are closures, so they are stored
    /// by id only. ``EnvSpec/fromJSON(_:registry:wrapperEntryPoints:)`` looks
    /// them up again in the registry.
    ///
    /// Options must hold JSON-compatible values: `Bool`, numbers, `String`,
    /// ``RenderMode``, arrays and string-keyed dictionaries of those, or any
    /// `Encodable` value.
    ///
    /// - Parameter prettyPrinted: Whether to indent the output.
    /// - Returns: The JSON text.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if an option can't be encoded.
    public func toJSON(prettyPrinted: Bool = false) throws -> String {
        try jsonValue().jsonString(prettyPrinted: prettyPrinted)
    }

    /// The spec as a ``JSONValue`` object.
    ///
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` if an option can't be encoded.
    public func jsonValue() throws -> JSONValue {
        var object: [String: JSONValue] = [
            "id": .string(id),
            "nondeterministic": .bool(nondeterministic),
            "order_enforce": .bool(orderEnforce),
            "disable_env_checker": .bool(disableEnvChecker),
            "autoreset": .bool(autoreset),
            "options": try EnvOptionsJSON.encode(options),
            "additional_wrappers": .array(
                try additionalWrappers.map { wrapper -> JSONValue in
                    JSONValue.object([
                        "id": .string(wrapper.id),
                        "options": try EnvOptionsJSON.encode(wrapper.options),
                    ])
                }
            ),
            "metadata": .object([
                "render_modes": .array(metadata.renderModes.map { .string($0.rawValue) }),
                "render_fps": metadata.renderFPS.map(JSONValue.int) ?? .null,
            ]),
        ]
        object["display_name"] = displayName.map(JSONValue.string) ?? .null
        object["description"] = description.map(JSONValue.string) ?? .null
        object["category"] = category.map { JSONValue.string($0.rawValue) } ?? .null
        if let rewardThreshold {
            object["reward_threshold"] = try JSONValue.number(rewardThreshold)
        } else {
            object["reward_threshold"] = .null
        }
        object["max_episode_steps"] = maxEpisodeSteps.map(JSONValue.int) ?? .null
        return .object(object)
    }

    /// Rebuilds a spec from JSON written by ``toJSON(prettyPrinted:)``.
    ///
    /// The entry point comes from the spec registered under the same id. Each
    /// additional wrapper is found in `wrapperEntryPoints`, then among the
    /// registered spec's own additional wrappers.
    ///
    /// - Parameters:
    ///   - json: JSON text produced by ``toJSON(prettyPrinted:)``.
    ///   - registry: The registry that holds the environment's entry point.
    ///   - wrapperEntryPoints: Entry points for additional wrappers, keyed by wrapper id.
    /// - Returns: The rebuilt spec.
    /// - Throws: If the JSON is malformed, the id isn't registered, or a wrapper can't be found.
    public static func fromJSON(
        _ json: String,
        registry: GymnazoRegistry = .shared,
        wrapperEntryPoints: [String: @Sendable (any Env, EnvOptions) throws -> any Env] = [:]
    ) async throws -> EnvSpec {
        let value: JSONValue
        do {
            value = try JSONValue(jsonString: json)
        } catch {
            throw GymnazoError.invalidConfiguration("EnvSpec JSON is not valid JSON.")
        }
        guard let object = value.objectValue, let id = object["id"]?.stringValue else {
            throw GymnazoError.invalidConfiguration("EnvSpec JSON needs a string id.")
        }
        guard let registered = await registry.registeredSpec(for: id) else {
            throw GymnazoError.unregisteredEnvironment(id: id)
        }

        var spec = registered
        if let value = object["display_name"] { spec.displayName = value.stringValue }
        if let value = object["description"] { spec.description = value.stringValue }
        if let value = object["category"] {
            spec.category = value.stringValue.flatMap(EnvCategory.init(rawValue:))
        }
        if let metadata = object["metadata"]?.objectValue {
            let modes = metadata["render_modes"]?.arrayValue?
                .compactMap { $0.stringValue.flatMap(RenderMode.init(rawValue:)) } ?? []
            spec.metadata = EnvMetadata(renderModes: modes, renderFPS: metadata["render_fps"]?.intValue)
        }
        if let value = object["reward_threshold"] { spec.rewardThreshold = value.doubleValue }
        if let value = object["max_episode_steps"] { spec.maxEpisodeSteps = value.intValue }
        if let value = object["nondeterministic"]?.boolValue { spec.nondeterministic = value }
        if let value = object["order_enforce"]?.boolValue { spec.orderEnforce = value }
        if let value = object["disable_env_checker"]?.boolValue { spec.disableEnvChecker = value }
        if let value = object["autoreset"]?.boolValue { spec.autoreset = value }
        if let value = object["options"] { spec.options = try EnvOptionsJSON.decode(value) }

        if let wrappers = object["additional_wrappers"]?.arrayValue {
            spec.additionalWrappers = try wrappers.map { wrapper in
                guard let wrapperID = wrapper["id"]?.stringValue else {
                    throw GymnazoError.invalidConfiguration("Each additional wrapper needs a string id.")
                }
                let options = try wrapper["options"].map(EnvOptionsJSON.decode) ?? [:]
                if let entryPoint = wrapperEntryPoints[wrapperID] {
                    return WrapperSpec(id: wrapperID, entryPoint: entryPoint, options: options)
                }
                if let known = registered.additionalWrappers.first(where: { $0.id == wrapperID }) {
                    return WrapperSpec(id: wrapperID, entryPoint: known.entryPoint, options: options)
                }
                throw GymnazoError.invalidConfiguration(
                    "No entry point for wrapper \(wrapperID); pass it in wrapperEntryPoints."
                )
            }
        }
        return spec
    }
}

extension GymnazoRegistry {
    /// The spec registered under `id`, after installing the bundled environments.
    func registeredSpec(for id: String) -> EnvSpec? {
        ensureInitialized()
        return spec(for: id)
    }
}

/// Converts creation options to and from JSON.
enum EnvOptionsJSON {
    static func encode(_ options: EnvOptions) throws -> JSONValue {
        var object: [String: JSONValue] = [:]
        for (key, value) in options.storage {
            guard let encoded = try encodeValue(value) else {
                throw GymnazoError.invalidConfiguration(
                    "Option \(key) of type \(type(of: value)) can't be encoded as JSON."
                )
            }
            object[key] = encoded
        }
        return .object(object)
    }

    static func decode(_ value: JSONValue) throws -> EnvOptions {
        guard let object = value.objectValue else {
            throw GymnazoError.invalidConfiguration("Options JSON must be an object.")
        }
        var options = EnvOptions()
        for (key, value) in object {
            if let decoded = decodeValue(value) {
                options[key] = decoded
            }
        }
        return options
    }

    /// Encodes one option value, or returns `nil` when it has no JSON form.
    static func encodeValue(_ value: any Sendable) throws -> JSONValue? {
        switch value {
        case let json as JSONValue: return json
        case let bool as Bool: return .bool(bool)
        case let int as Int: return .int(int)
        case let int as Int32: return .int(Int(int))
        case let double as Double: return try .number(double)
        case let float as Float: return try .number(Double(float))
        case let string as String: return .string(string)
        case let mode as RenderMode: return .string(mode.rawValue)
        case let schedule as FrozenLakeRewardSchedule:
            return .array([try .number(schedule.goal), try .number(schedule.hole), try .number(schedule.frozen)])
        case let array as [any Sendable]:
            var elements: [JSONValue] = []
            for element in array {
                guard let encoded = try encodeValue(element) else { return nil }
                elements.append(encoded)
            }
            return .array(elements)
        case let dictionary as [String: any Sendable]:
            var object: [String: JSONValue] = [:]
            for (key, element) in dictionary {
                guard let encoded = try encodeValue(element) else { return nil }
                object[key] = encoded
            }
            return .object(object)
        case let encodable as any Encodable:
            return try? JSONValue.encoding(encodable)
        default:
            return nil
        }
    }

    /// Decodes one option value into the plain Swift types the option parsers read.
    ///
    /// Arrays become `[Bool]`, `[Int]`, `[Double]`, `[String]` or `[[String]]` when their
    /// elements share a type, so options such as FrozenLake's `desc` round-trip.
    static func decodeValue(_ value: JSONValue) -> (any Sendable)? {
        switch value {
        case .null: return nil
        case .bool(let bool): return bool
        case .int(let int): return int
        case .double(let double): return double
        case .string(let string): return string
        case .object(let object):
            return object.compactMapValues { decodeValue($0) } as [String: any Sendable]
        case .array(let elements):
            if elements.isEmpty { return [String]() }
            if let bools = allOf(elements, \.boolValue) { return bools }
            if elements.allSatisfy({ if case .int = $0 { return true } else { return false } }) {
                return elements.compactMap(\.intValue)
            }
            if let doubles = allOf(elements, \.doubleValue) { return doubles }
            if let strings = allOf(elements, \.stringValue) { return strings }
            let nested = elements.compactMap { decodeValue($0) }
            if let rows = nested as? [[String]], rows.count == elements.count { return rows }
            return nested
        }
    }

    private static func allOf<T>(_ elements: [JSONValue], _ read: (JSONValue) -> T?) -> [T]? {
        var values: [T] = []
        values.reserveCapacity(elements.count)
        for element in elements {
            guard let value = read(element) else { return nil }
            values.append(value)
        }
        return values
    }
}
