//
// WrapperAttributes.swift
//

/// Typed lookup through a wrapper stack, the Swift form of Gymnasium's
/// `get_wrapper_attr`, `set_wrapper_attr` and `has_wrapper_attr`.
///
/// Gymnasium looks attributes up by name. Here the lookup is by type: the search
/// starts at the outermost environment and follows each ``Wrapper/env`` inward,
/// stopping at the first environment that is a `T`. The base environment is
/// included, so `env.wrapper(of: CartPole.self)` finds the unwrapped CartPole.
///
/// ```swift
/// var env = try await Gymnazo.make("CartPole-v1", recordEpisodeStatistics: true)
/// let episodes = env.wrapperAttribute(\RecordEpisodeStatistics.episodeCount)
/// env.updateWrapper(of: CartPole.self) { $0.renderMode = .rgbArray }
/// ```
extension Env {
    /// The environments in the stack, from this one inward to the base environment.
    public var wrapperStack: [any Env] {
        var stack: [any Env] = [self]
        var current: any Env = self
        while let wrapper = current as? any Wrapper {
            current = wrapper.env
            stack.append(current)
        }
        return stack
    }

    /// The outermost environment in the stack that is a `T`.
    ///
    /// - Parameter type: The wrapper or environment type to find. It may be a protocol.
    /// - Returns: The first match from the outside in, or `nil`.
    public func wrapper<T>(of type: T.Type = T.self) -> T? {
        var current: any Env = self
        while true {
            if let match = current as? T { return match }
            guard let wrapper = current as? any Wrapper else { return nil }
            current = wrapper.env
        }
    }

    /// Whether the stack holds an environment of type `T`, like Gymnasium's `has_wrapper_attr`.
    ///
    /// - Parameter type: The wrapper or environment type to find.
    public func hasWrapper<T>(_ type: T.Type) -> Bool {
        wrapper(of: type) != nil
    }

    /// Reads a property from the outermost `T` in the stack, like Gymnasium's `get_wrapper_attr`.
    ///
    /// - Parameter keyPath: The property to read, rooted at the wrapper type.
    /// - Returns: The value, or `nil` when the stack holds no `T`.
    public func wrapperAttribute<T, Value>(_ keyPath: KeyPath<T, Value>) -> Value? {
        wrapper(of: T.self)?[keyPath: keyPath]
    }

    /// Sets a property on the outermost `T` in the stack, like Gymnasium's `set_wrapper_attr`.
    ///
    /// Value-type wrappers are copied, changed and written back into the stack, so the
    /// change is visible through this environment afterwards.
    ///
    /// - Parameters:
    ///   - keyPath: The property to set, rooted at the wrapper type.
    ///   - value: The new value.
    /// - Returns: `true` if a `T` was found and updated.
    @discardableResult
    public mutating func setWrapperAttribute<T, Value>(
        _ keyPath: WritableKeyPath<T, Value>,
        _ value: Value
    ) -> Bool {
        updateWrapper(of: T.self) { $0[keyPath: keyPath] = value }
    }

    /// Changes the outermost `T` in the stack in place.
    ///
    /// - Parameters:
    ///   - type: The wrapper or environment type to change.
    ///   - body: Receives the match as `inout`; its changes are written back into the stack.
    /// - Returns: `true` if a `T` was found.
    @discardableResult
    public mutating func updateWrapper<T>(
        of type: T.Type,
        _ body: (inout T) throws -> Void
    ) rethrows -> Bool {
        var erased: any Env = self
        guard try WrapperStack.update(&erased, type, body) else { return false }
        guard let updated = erased as? Self else { return false }
        self = updated
        return true
    }
}

enum WrapperStack {
    static func update<T>(
        _ env: inout any Env,
        _ type: T.Type,
        _ body: (inout T) throws -> Void
    ) rethrows -> Bool {
        if var match = env as? T {
            try body(&match)
            guard let updated = match as? any Env else { return false }
            env = updated
            return true
        }
        guard var wrapper = env as? any Wrapper else { return false }
        var inner = wrapper.env
        guard try update(&inner, type, body) else { return false }
        wrapper.env = inner
        env = wrapper
        return true
    }
}
