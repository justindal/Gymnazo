//
//  VectorAttributes.swift
//

/// Typed sub-environment attribute access, the Swift form of Gymnasium's
/// `VectorEnv.get_attr` and `VectorEnv.set_attr`.
///
/// Gymnasium looks attributes up by name on each sub-environment, searching its
/// wrapper stack. Here the lookup is by type: in each sub-environment the search
/// starts at the outermost environment and follows each ``Wrapper/env`` inward,
/// stopping at the first environment that is a `T`. All of these run through
/// ``VectorEnv/call(_:)``, so they work through any ``VectorWrapper``.
///
/// ```swift
/// let envs = try await Gymnazo.makeVec("CartPole-v1", numEnvs: 4)
/// let thresholds = try envs.getAttr(\CartPole.x_threshold)
/// try envs.setAttr(\CartPole.state, values: [[0, 0, 0.1, 0], [0, 0, -0.1, 0], nil, nil])
/// let modes = try envs.getAttr { $0.renderMode }
/// ```
extension VectorEnv {
    /// Reads a value from every sub-environment.
    ///
    /// - Parameter body: Reads the value from one sub-environment.
    /// - Returns: The value of each sub-environment, in slot order.
    /// - Throws: If the vector is closed or `body` throws.
    public func getAttr<Value>(_ body: (any Env) throws -> Value) throws -> [Value] {
        try call { env in try body(env) }
    }

    /// Reads a property of the outermost `T` in every sub-environment's wrapper stack.
    ///
    /// - Parameter keyPath: The property to read, rooted at the wrapper or environment type.
    /// - Returns: The value of each sub-environment, in slot order.
    /// - Throws: If a sub-environment's stack holds no `T`, or the vector is closed.
    public func getAttr<T, Value>(_ keyPath: KeyPath<T, Value>) throws -> [Value] {
        try call { env in
            guard let match = VectorAttributeLookup.find(T.self, in: env) else {
                throw VectorAttributeLookup.missing(T.self)
            }
            return match[keyPath: keyPath]
        }
    }

    /// Sets a property of the outermost `T` in every sub-environment's wrapper stack to `value`.
    ///
    /// Value-type wrappers are copied, changed and written back, so the change stays in the vector.
    ///
    /// - Parameters:
    ///   - keyPath: The property to set, rooted at the wrapper or environment type.
    ///   - value: The value every sub-environment receives.
    /// - Throws: If a sub-environment's stack holds no `T`, or the vector is closed.
    public func setAttr<T, Value>(_ keyPath: WritableKeyPath<T, Value>, _ value: Value) throws {
        try setAttr(keyPath, values: Array(repeating: value, count: numEnvs))
    }

    /// Sets a property of the outermost `T` in each sub-environment's wrapper stack,
    /// one value per sub-environment.
    ///
    /// Every sub-environment is checked for a `T` before any of them is changed.
    ///
    /// - Parameters:
    ///   - keyPath: The property to set, rooted at the wrapper or environment type.
    ///   - values: One value per sub-environment, in slot order.
    /// - Throws: If `values.count != numEnvs`, a sub-environment's stack holds no `T`,
    ///   or the vector is closed.
    public func setAttr<T, Value>(
        _ keyPath: WritableKeyPath<T, Value>,
        values: [Value]
    ) throws {
        guard values.count == numEnvs else {
            throw GymnazoError.invalidConfiguration(
                "setAttr needs one value per environment: got \(values.count) values for \(numEnvs) environments."
            )
        }
        let found = try call { env in VectorAttributeLookup.find(T.self, in: env) != nil }
        guard found.allSatisfy({ $0 }) else {
            throw VectorAttributeLookup.missing(T.self)
        }
        var index = 0
        _ = try call { env in
            defer { index += 1 }
            let value = values[index]
            guard VectorAttributeLookup.update(&env, T.self, { $0[keyPath: keyPath] = value }) else {
                throw VectorAttributeLookup.missing(T.self)
            }
        }
    }
}

enum VectorAttributeLookup {
    static func find<T>(_ type: T.Type, in env: any Env) -> T? {
        var current = env
        while true {
            if let match = current as? T { return match }
            guard let wrapper = current as? any Wrapper else { return nil }
            current = wrapper.env
        }
    }

    static func update<T>(
        _ env: inout any Env,
        _ type: T.Type,
        _ body: (inout T) -> Void
    ) -> Bool {
        if var match = env as? T {
            body(&match)
            guard let updated = match as? any Env else { return false }
            env = updated
            return true
        }
        guard var wrapper = env as? any Wrapper else { return false }
        var inner = wrapper.env
        guard update(&inner, type, body) else { return false }
        wrapper.env = inner
        env = wrapper
        return true
    }

    static func missing<T>(_ type: T.Type) -> GymnazoError {
        GymnazoError.invalidConfiguration(
            "A sub-environment has no \(T.self) in its wrapper stack."
        )
    }
}
