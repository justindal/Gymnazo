/// Architecture specification for actor-critic networks.
public enum NetArch: Sendable, Equatable, Codable {
    /// The same hidden layer sizes for the actor and the critic.
    case shared([Int])
    /// Separate hidden layer sizes for the actor and the critic.
    case separate(actor: [Int], critic: [Int])
}

extension NetArch {
    /// The actor's hidden layer sizes.
    public var actor: [Int] {
        switch self {
        case .shared(let dims):
            return dims
        case .separate(let actor, _):
            return actor
        }
    }

    /// The critic's hidden layer sizes.
    public var critic: [Int] {
        switch self {
        case .shared(let dims):
            return dims
        case .separate(_, let critic):
            return critic
        }
    }
}
