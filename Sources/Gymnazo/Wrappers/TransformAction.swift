import MLX

/// Applies a closure to each action before it reaches the inner environment.
///
/// Mirrors Gymnasium's `TransformAction`. Pass `actionSpace` when the wrapper accepts actions
/// from a different space than the inner environment.
///
/// ```swift
/// var env = Pendulum().actionsTransformed(
///     actionSpace: Box(low: -1, high: 1, shape: [1])
/// ) { $0 * 2 }
/// ```
public struct TransformAction: Wrapper {
    public var env: any Env
    /// Maps an action from the wrapper's ``actionSpace`` to the wrapped environment's.
    public let transform: (MLXArray) throws -> MLXArray
    public let actionSpace: any Space

    /// Creates an action-transforming wrapper.
    ///
    /// - Parameters:
    ///   - env: The environment to wrap.
    ///   - transform: Maps wrapper actions to actions for the inner environment.
    ///   - actionSpace: Space of actions the wrapper accepts. Defaults to the inner action space.
    public init(
        env: any Env,
        transform: @escaping (MLXArray) throws -> MLXArray,
        actionSpace: (any Space)? = nil
    ) {
        self.env = env
        self.transform = transform
        self.actionSpace = actionSpace ?? env.actionSpace
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        try env.step(transform(action))
    }
}
