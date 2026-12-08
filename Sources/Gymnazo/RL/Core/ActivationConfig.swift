import MLXNN

/// The activation function placed after each hidden layer.
public enum ActivationConfig: String, Sendable, Codable {
    /// Rectified linear unit.
    case relu
    /// Hyperbolic tangent.
    case tanh

    /// Creates the activation layer.
    public func make() -> any UnaryLayer {
        switch self {
        case .relu:
            return ReLU()
        case .tanh:
            return Tanh()
        }
    }
}
